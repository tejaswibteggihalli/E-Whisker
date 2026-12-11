"""Unweighted RF training with grouped validation and bounded model complexity."""
from __future__ import annotations

import hashlib
import json
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from core import (LABELS, WINDOW, STRIDE, FEATURE_VERSION, CONFIDENCE, IDLE_CONFIDENCE, STREAK,
                  evaluate, load_trial, recordings, split_training_trials)
from model_format import save_bundle

MAX_WINDOWS_PER_RECORDING = 8
PARAMETERS = (
    dict(max_depth=6, min_samples_leaf=5),
    dict(max_depth=8, min_samples_leaf=4),
    dict(max_depth=10, min_samples_leaf=6),
)


def limited_windows(all_windows):
    non_overlapping = all_windows[::max(1, WINDOW//STRIDE)]
    if len(non_overlapping) > MAX_WINDOWS_PER_RECORDING:
        ids=np.linspace(0,len(non_overlapping)-1,MAX_WINDOWS_PER_RECORDING,dtype=int)
        non_overlapping=non_overlapping[ids]
    return non_overlapping


def grouped_trials(metas):
    sessions=defaultdict(list)
    for m in metas:
        if not m.get("split_group"):
            sessions[(m["label"],m.get("session",""))].append(m)
    for (label,session),items in sessions.items():
        if len(items)<20:
            continue
        items.sort(key=lambda m:(m["created_utc"],m["path"].name))
        size=max(5,min(10,round(len(items)/5)))
        token=hashlib.sha256(f"{label}:{session}".encode()).hexdigest()[:12]
        for i,m in enumerate(items):
            m["split_group"]=f"temporal_{label}_{token}_{i//size:03d}"
    return metas


def make_model(params):
    return RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=1,
        max_features="sqrt",max_samples=.8,bootstrap=True,class_weight=None,**params)


def train_protected(root):
    root=Path(root).resolve()
    metas=recordings(root,"train")
    unique=[]; duplicate_files=[]; seen={}
    for m in metas:
        previous=seen.get(m["sha256"])
        if previous:
            if previous["label"]!=m["label"]:
                raise ValueError("Identical raw data has conflicting material labels")
            duplicate_files.append(m["path"].name)
            continue
        seen[m["sha256"]]=m;unique.append(m)
    metas=grouped_trials(unique)
    fitting,validation=split_training_trials(metas)
    fingerprint=hashlib.sha256(json.dumps(dict(
        records=sorted((m["path"].name,m["sha256"],m["label"],m.get("split_group",m["path"].name)) for m in metas),
        settings=list(PARAMETERS),max_windows=MAX_WINDOWS_PER_RECORDING,feature_version=FEATURE_VERSION,
        n_estimators=300,max_samples=.8,weights="none"),sort_keys=True).encode()).hexdigest()
    pointer=root/"latest_model.txt"
    legacy_pointer=False
    if pointer.exists():
        legacy_pointer=Path(pointer.read_text(encoding="utf-8").strip()).suffix.lower() in (".joblib",".pkl",".pickle")
    if pointer.exists() and not legacy_pointer:
        from core import load_latest
        previous=load_latest(root)
        if previous and previous.get("training_fingerprint")==fingerprint:
            return previous
    cache={m["path"].name:limited_windows(load_trial(m)) for m in fitting}
    labels=np.asarray([m["label"] for m in fitting])
    groups=np.asarray([m.get("split_group",m["path"].name) for m in fitting])
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=2026)
    folds=list(splitter.split(np.zeros(len(labels)),labels,groups))
    for fit_ids,val_ids in folds:
        if set(groups[fit_ids]) & set(groups[val_ids]):
            raise ValueError("Acquisition group crosses an internal validation fold")
        if set(labels[fit_ids]) != set(LABELS) or set(labels[val_ids]) != set(LABELS):
            raise ValueError("Need more distinct recording groups per material")
    candidates=[]
    for params in PARAMETERS:
        actual=[]; predicted=[];fold_scores=[]
        for fit_ids,val_ids in folds:
            xs=[cache[fitting[i]["path"].name] for i in fit_ids]
            ys=[np.repeat(labels[i],len(cache[fitting[i]["path"].name])) for i in fit_ids]
            model=make_model(params)
            model.fit(np.concatenate(xs),np.concatenate(ys))
            fold_actual=[];fold_pred=[]
            for i in val_ids:
                p=model.predict_proba(cache[fitting[i]["path"].name])
                # Average scores avoid alphabetical tie-breaking from vote counts.
                guess=str(model.classes_[int(p.mean(axis=0).argmax())])
                fold_actual.append(str(labels[i]));fold_pred.append(guess)
            actual.extend(fold_actual);predicted.extend(fold_pred)
            fold_scores.append(float(balanced_accuracy_score(fold_actual,fold_pred)))
        candidates.append(dict(parameters=params,balanced_accuracy=float(balanced_accuracy_score(actual,predicted)),fold_scores=fold_scores))
    best=max(candidates,key=lambda c:(c["balanced_accuracy"],-c["parameters"]["max_depth"],c["parameters"]["min_samples_leaf"]))
    xs=[cache[m["path"].name] for m in fitting]
    ys=[np.repeat(m["label"],len(x)) for m,x in zip(fitting,xs)]
    model=make_model(best["parameters"])
    model.fit(np.concatenate(xs),np.concatenate(ys))
    bundle=dict(model=model,model_id=uuid.uuid4().hex,created_utc=datetime.now(timezone.utc).isoformat(),
        feature_version=FEATURE_VERSION,window=WINDOW,stride=STRIDE,confidence=CONFIDENCE,
        idle_confidence=IDLE_CONFIDENCE,streak=STREAK,
        class_multipliers={label:1 for label in LABELS},class_weight_used=False,sample_weight_used=False,
        training_weighting="No class weights or sample weights; capped non-overlapping windows per recording",
        training_fingerprint=fingerprint,max_training_windows_per_recording=MAX_WINDOWS_PER_RECORDING,
        training_windows_per_class=dict(Counter(str(v) for y in ys for v in y)),
        fitting_files=[m["path"].name for m in fitting],validation_files=[m["path"].name for m in validation],
        training_hashes=[m["sha256"] for m in metas],excluded_duplicate_files=duplicate_files,
        fitting_groups=sorted({m.get("split_group",m["path"].name) for m in fitting}),
        validation_groups=sorted({m.get("split_group",m["path"].name) for m in validation}),
        cross_validation=candidates,selected_parameters=best["parameters"],
        protection_note="No method guarantees absence of overfitting. Whole acquisition blocks stay together; tree depth and leaf size are constrained; hyperparameters use fitting-data CV only. Previously inspected validation and earlier diagnostic tests are development evidence.")
    bundle["validation"]=evaluate(bundle,validation)
    folder=root/"models"/bundle["model_id"];folder.mkdir(parents=True)
    save_bundle(folder/"forest.npz",bundle)
    (folder/"validation.json").write_text(json.dumps({k:v for k,v in bundle.items() if k!="model"},indent=2),encoding="utf-8")
    for m in metas:
        if m.get("split_group"):
            path=m["path"].with_suffix(".json")
            saved=json.loads(path.read_text(encoding="utf-8"));saved["split_group"]=m["split_group"]
            temporary=path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(saved,indent=2),encoding="utf-8");temporary.replace(path)
    pointer.write_text((folder.relative_to(root)/"forest.npz").as_posix(),encoding="utf-8")
    return bundle


if __name__=="__main__":
    from core import train
    from launch import DATA
    b=train(DATA)
    print(json.dumps({k:b[k] for k in ("model_id","selected_parameters","cross_validation","training_windows_per_class")},indent=2))
    print("VALIDATION",b["validation"]["confusion_matrix"],flush=True)
