"""Verify the final dataset and evaluate saved test recordings without training."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from core import LABELS, CSV_FIELDS, Decision, class_scores, load_latest, load_trial, recordings


def audit(root):
    root=Path(root).resolve()
    bundle=load_latest(root)
    if bundle is None:
        raise ValueError("No trained model")
    train=recordings(root,"train")
    if not train:
        raise ValueError("No training recordings found. The public package omits private sensor data; pass a local campaign directory with --data.")
    index={m["path"].name:m for m in train}
    fitting=set(bundle["fitting_files"])
    validation=set(bundle["validation_files"])
    expected=set(index)-set(bundle.get("excluded_duplicate_files",[]))
    if fitting & validation or fitting | validation != expected:
        raise ValueError("Model fitting/validation membership does not match training dataset")
    if set(bundle["training_hashes"]) != {index[name]["sha256"] for name in expected}:
        raise ValueError("Model does not cover exactly the saved training recordings")
    if set(bundle["fitting_groups"]) & set(bundle["validation_groups"]):
        raise ValueError("Acquisition group crosses fitting and validation")
    by_class={label:[] for label in LABELS}
    duplicate_signals={}
    hashes_checked=0
    for path in sorted((root/"recordings").glob("*.json")):
        meta=json.loads(path.read_text(encoding="utf-8"))
        raw_path=path.with_suffix(".csv")
        if hashlib.sha256(raw_path.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError(f"Changed or missing raw file: {raw_path.name}")
        with raw_path.open(newline="",encoding="utf-8") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames)!=CSV_FIELDS:
                raise ValueError(f"Wrong raw CSV columns: {raw_path.name}")
            a=np.asarray([[int(row[k]) for k in ("w1","w2","w3")] for row in reader])
        hashes_checked+=1
        if len(a) and np.any((a<0)|(a>4095)):
            raise ValueError(f"Invalid ADC data: {raw_path.name}")
        if meta["phase"]!="train" or not meta["usable"]:
            continue
        signal_hash=hashlib.sha256(a.astype("<u2").tobytes()).hexdigest()
        duplicate_signals.setdefault(signal_hash,[]).append(raw_path.name)
        by_class[meta["label"]].append(dict(file=raw_path.name,samples=len(a),
            ac_rms=a.std(axis=0).tolist(),arrival_hz=meta.get("quality",{}).get("arrival_hz"),
            created_utc=meta["created_utc"]))
    details={}
    for label,values in by_class.items():
        rates=[r["arrival_hz"] for r in values if r["arrival_hz"]]
        saved=[r for r in bundle["validation"]["per_recording"] if r["actual"]==label]
        windows=sum(r["windows"] for r in saved)
        details[label]=dict(recordings=len(values),fitting=sum(index[n]["label"]==label for n in fitting),
            validation=sum(index[n]["label"]==label for n in validation),
            total_raw_samples=sum(r["samples"] for r in values),
            median_ac_rms=np.median([r["ac_rms"] for r in values],axis=0).tolist(),
            median_arrival_hz=float(np.median(rates)) if rates else None,
            stable_validation_coverage=sum(r["accepted_windows"] for r in saved)/windows,
            first_recording=min(r["created_utc"] for r in values),last_recording=max(r["created_utc"] for r in values))
    test_details=[]
    model=bundle["model"]
    for meta in recordings(root,"test"):
        p=model.predict_proba(load_trial(meta))
        raw=model.classes_[p.argmax(axis=1)]
        counts=Counter(map(str,raw))
        decision=Decision()
        displayed=Counter(decision.update(row,model.classes_) for row in p)
        with meta["path"].open(newline="",encoding="utf-8") as f:
            test_raw=np.asarray([[int(row[k]) for k in ("w1","w2","w3")] for row in csv.DictReader(f)])
        test_details.append(dict(file=meta["path"].name,actual=meta["label"],
            majority=counts.most_common(1)[0][0],windows=len(p),raw_predictions=dict(counts),
            offline_display=dict(displayed),mean_scores=class_scores(p.mean(axis=0),model.classes_),
            ac_rms=test_raw.std(axis=0).tolist()))
    summary=dict(created_utc=datetime.now(timezone.utc).isoformat(),model_id=bundle["model_id"],
        classes=list(LABELS),model_column_order=list(map(str,model.classes_)),
        hashes_checked=hashes_checked,class_weights=bundle["class_multipliers"],
        sample_weight_used=bundle.get("sample_weight_used",True),
        training_windows_per_class=bundle.get("training_windows_per_class"),data=details,
        exact_duplicate_signals=[v for v in duplicate_signals.values() if len(v)>1],
        channel_feature_importance=model.feature_importances_.reshape(3,14).sum(axis=1).tolist(),
        validation=bundle["validation"],fresh_test_recordings=test_details,
        limitations="Validation is development evidence. Legacy serial data lacks device timestamps/sequence numbers, so matching file hashes do not prove no sample loss during original acquisition. Live display coverage differs from full-window offline replay. New test recordings never enter training.")
    reports=root/"reports"
    reports.mkdir(exist_ok=True)
    (reports/"audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    lines=["# Final data/model audit", "",f"Model: `{bundle['model_id']}`.","",
           f"Verified {hashes_checked} raw file hashes, schema, ADC range and exact training membership.",
           "No class-score multipliers are applied. See JSON for whether fitting uses sample weights and its window counts.","",
           "| Class | Recordings | Fitting | Validation | Raw samples | Stable validation display coverage |",
           "|---|---:|---:|---:|---:|---:|"]
    for label,values in details.items():
        lines.append(f"| {label} | {values['recordings']} | {values['fitting']} | {values['validation']} | {values['total_raw_samples']} | {values['stable_validation_coverage']:.1%} |")
    lines += ["","The model's estimator columns are mapped by label, not key/display order.",
              "Raw recordings retain all three channels. Feature extraction preserves amplitude and shape; only each window's DC level is removed.",
              "The fixed feature vector is a summary, not a copy of the whole waveform. The raw CSVs remain available.","",
              "Sandpaper and cardboard were recorded in different periods. Median channel-3 AC RMS is about "
              f"{details['sandpaper']['median_ac_rms'][2]:.2f} for sandpaper versus {details['cardboard']['median_ac_rms'][2]:.2f} for cardboard. "
              "This observed acquisition difference can confound material recognition; it is not a hardware fault diagnosis.","",
              "A confirmed UI bug was fixed: stale, interrupted or clipped acquisition now clears old confidence scores and class colors as well as the large class label. "
              "Previously old material scores could remain visible without a valid new window.","",
              "Tests listed below are evaluated without entering fitting.","",
              "| Fresh test class | Recordings | Correct majority predictions |","|---|---:|---:|"]
    for label in LABELS:
        values=[r for r in test_details if r["actual"]==label]
        lines.append(f"| {label} | {len(values)} | {sum(r['majority']==label for r in values)} |")
    current_sandpaper=[r for r in test_details if r["actual"]=="sandpaper"]
    if current_sandpaper:
        new_rms=np.median([r["ac_rms"] for r in current_sandpaper],axis=0)
        lines += ["",f"Current sandpaper test median W3 AC RMS is {new_rms[2]:.2f}, versus "
                  f"{details['sandpaper']['median_ac_rms'][2]:.2f} in the stored sandpaper training data. "
                  "The classifier assigns substantial importance to W3 features. This measurable change in input distribution is consistent with the current misclassifications, "
                  "but does not by itself identify the physical or acquisition cause. The fresh tests remain outside training."]
    lines += ["",summary["limitations"],"", "Per-recording test scores and complete validation results are in `audit.json`."]
    (reports/"audit.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Audit a local E-Whisker training dataset.")
    parser.add_argument("--data",type=Path,help="Local campaign directory containing training recordings")
    args=parser.parse_args()
    from launch import DATA
    result=audit(args.data or DATA)
    print(json.dumps({k:result[k] for k in ("model_id","hashes_checked","data","exact_duplicate_signals","fresh_test_recordings")},indent=2))
