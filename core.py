"""Raw recordings, shared window features, and recording-level RF evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from model_format import load_bundle

LABELS = ("idle", "sandpaper", "cardboard")
KEYS = dict(zip("hjk", LABELS))
WINDOW = 256
STRIDE = 64
FEATURE_VERSION = 1
CONFIDENCE = 0.65
IDLE_CONFIDENCE = 0.35
STREAK = 3
CSV_FIELDS = ("host_ns", "sequence", "device_us", "w1", "w2", "w3")


def class_scores(probabilities, classes):
    """Map estimator columns by their labels, never by display/key order."""
    if len(probabilities) != len(classes) or set(map(str, classes)) != set(LABELS):
        raise ValueError("Classifier output does not match the three material classes")
    scores = {str(label): float(value) for label, value in zip(classes, probabilities)}
    if (not all(np.isfinite(p) and 0 <= p <= 1 for p in scores.values()) or
            not np.isclose(sum(scores.values()), 1., atol=1e-6)):
        raise ValueError("Invalid classifier scores")
    return {label: scores[label] for label in LABELS}


def parse_line(line: str):
    """Return (sequence, device_us, w1, w2, w3); None for headers/debug."""
    if len(line) > 4096:
        return None
    if "W1:" in line:
        values = re.findall(r"\bW([123]):\s*(\d+)\b", line)
        try:
            channels = {int(k): int(v) for k, v in values}
        except ValueError:
            return None
        if set(channels) != {1, 2, 3}:
            return None
        result = (None, None, *(channels[i] for i in (1, 2, 3)))
    else:
        parts = line.strip().split(",")
        if len(parts) not in (3, 4, 5):
            return None
        try:
            values = [int(p.strip()) for p in parts]
        except ValueError:
            return None
        result = ((None, None, *values) if len(values) == 3 else
                  (None, *values) if len(values) == 4 else tuple(values))
    if any(v < 0 or v > 4095 for v in result[-3:]):
        return None
    if any(v is not None and not 0 <= v < 2**32 for v in result[:2]):
        return None
    return result


def features(raw):
    """42 features; spectral coordinates are cycles/sample, not assumed Hz."""
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (WINDOW, 3) or not np.isfinite(raw).all():
        raise ValueError(f"Expected {WINDOW} finite three-channel samples")
    x = raw - raw.mean(axis=0)
    rms = np.sqrt(np.mean(x*x, axis=0))
    z = x / np.maximum(rms, 1e-9)
    power = np.abs(np.fft.rfft(x * np.hanning(WINDOW)[:, None], axis=0))**2
    power[0] = 0
    total = np.maximum(power.sum(axis=0), 1e-12)
    freq = np.fft.rfftfreq(WINDOW)
    values = [rms, np.ptp(x, axis=0), np.mean(np.abs(x), axis=0),
              np.max(np.abs(z), axis=0), np.mean(z**4, axis=0),
              np.mean(x[1:] * x[:-1] < 0, axis=0),
              np.sqrt(np.mean(np.diff(x, axis=0)**2, axis=0)),
              (power * freq[:, None]).sum(axis=0) / total,
              freq[np.argmax(power, axis=0)],
              np.mean(np.abs(np.diff(z, axis=0)), axis=0)]
    for lo, hi in ((0, .0625), (.0625, .125), (.125, .25), (.25, .501)):
        values.append(power[(freq >= lo) & (freq < hi)].sum(axis=0) / total)
    return np.asarray(values).T.ravel()


class Decision:
    """Same conservative display rule in the dashboard and offline evaluation."""
    def __init__(self):
        self.candidate = None
        self.count = 0
        # Idle is the safe starting state. A material requires repeated
        # high-confidence windows before the display leaves idle.
        self.accepted = "idle"

    def update(self, probabilities, classes):
        class_scores(probabilities, classes)
        index = int(np.argmax(probabilities))
        label = str(classes[index])
        threshold = IDLE_CONFIDENCE if label == "idle" else CONFIDENCE
        if probabilities[index] < threshold:
            self.candidate, self.count = None, 0
            if self.accepted == "idle":
                return "idle"
            return "uncertain"
        self.count = self.count + 1 if self.candidate == label else 1
        self.candidate = label
        if self.count < STREAK:
            return "settling"
        self.accepted = label
        return label


def inspect_recording(rows):
    a = np.asarray([r[-3:] for r in rows], dtype=float)
    if len(a) < WINDOW + 2 * STRIDE:
        raise ValueError(f"Too short: need at least {WINDOW + 2*STRIDE} samples")
    if np.any((a <= 2) | (a >= 4093)):
        raise ValueError("ADC rail clipping detected; raw file retained but excluded")
    seq = [r[1] for r in rows]
    stamps = [r[2] for r in rows]
    host_seconds = (rows[-1][0]-rows[0][0])/1e9
    quality = {"samples": len(a), "timing": "host arrival only; sample timing unverified",
               "host_duration_s": host_seconds,
               "arrival_hz": (len(a)-1)/host_seconds if host_seconds > 0 else None}
    if all(v is not None for v in seq):
        if any(((b-a) % 2**32) != 1 for a, b in zip(seq, seq[1:])):
            raise ValueError("Sequence gap/reset detected; recording excluded")
    if all(v is not None for v in stamps):
        dt = np.asarray([(b-a) % 2**32 for a, b in zip(stamps, stamps[1:])])
        median = float(np.median(dt))
        if median <= 0 or np.any(dt <= 0) or np.max(dt) > 3*median:
            raise ValueError("Timestamp gap/reset detected; recording excluded")
        quality.update(timing="device timestamps", sample_hz=float(1e6/np.mean(dt)),
                       interval_us_median=median, interval_us_p99=float(np.percentile(dt, 99)))
    return a, quality


def save_recording(root, rows, label, phase, session, notes, issue=None):
    root = Path(root)
    if label not in LABELS or phase not in ("train", "test"):
        raise ValueError("Invalid label/phase")
    folder = root / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:10]
    path = folder / (stem + ".csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        writer.writerows(rows)
    meta = dict(label=label, phase=phase, session=session, notes=notes,
                created_utc=datetime.now(timezone.utc).isoformat(), csv=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), usable=False)
    try:
        _, quality = inspect_recording(rows)
        if issue:
            raise ValueError(issue)
        meta.update(quality=quality, usable=True)
    except ValueError as e:
        meta["reason"] = str(e)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    temporary.replace(path.with_suffix(".json"))
    return path, meta


def recordings(root, phase):
    result = []
    for path in sorted((Path(root) / "recordings").glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["phase"] == phase and meta["usable"]:
            if meta["label"] not in LABELS:
                raise ValueError(f"{path.name}: unsupported material label {meta['label']}")
            meta["path"] = path.with_suffix(".csv")
            result.append(meta)
    return result


def load_trial(meta):
    path = meta["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Recording changed: {path.name}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = [[int(r[k]) if r[k] else None for k in CSV_FIELDS] for r in csv.DictReader(f)]
    raw, _ = inspect_recording(rows)
    return np.asarray([features(raw[i:i+WINDOW]) for i in range(0, len(raw)-WINDOW+1, STRIDE)])


def counts(root, phase):
    trials = recordings(root, phase)
    return {label: sum(m["label"] == label for m in trials) for label in LABELS}


def metrics(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=list(LABELS), average="macro", zero_division=0)),
                confusion_labels=list(LABELS),
                confusion_matrix=confusion_matrix(y, pred, labels=list(LABELS)).tolist(),
                per_class=classification_report(y, pred, labels=list(LABELS), output_dict=True, zero_division=0))


def wilson(correct, total):
    if not total:
        return [0., 1.]
    z = 1.96
    p = correct / total
    center = (p + z*z/(2*total)) / (1+z*z/total)
    half = z * np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1+z*z/total)
    return [float(center-half), float(center+half)]


def evaluate(bundle, trials):
    if not trials:
        raise ValueError("No usable recordings in this evaluation set")
    model = bundle["model"]
    truth, guesses, win_truth, win_guess, detail = [], [], [], [], []
    stable_correct = stable_total = stable_accepted = 0
    timing = []
    for meta in trials:
        import time
        x = load_trial(meta)
        start = time.perf_counter()
        probabilities = model.predict_proba(x)
        timing.append((time.perf_counter()-start)*1000/len(x))
        # Majority of window classifications, one vote per independent recording.
        window_labels = model.classes_[probabilities.argmax(axis=1)]
        votes = np.array([np.sum(window_labels == label) for label in model.classes_])
        guess = str(model.classes_[int(votes.argmax())])
        truth.append(meta["label"])
        guesses.append(guess)
        win_truth.extend([meta["label"]]*len(x))
        win_guess.extend(window_labels.tolist())
        decision = Decision()
        displayed = [decision.update(p, model.classes_) for p in probabilities]
        accepted = [s for s in displayed if s in LABELS]
        stable_total += len(displayed)
        stable_accepted += len(accepted)
        stable_correct += sum(s == meta["label"] for s in accepted)
        detail.append(dict(file=meta["path"].name, actual=meta["label"], predicted=guess,
                           windows=len(x), accepted_windows=len(accepted), session=meta["session"]))
    result = metrics(truth, guesses)
    result["per_class_recording_accuracy"] = {}
    for label in LABELS:
        pairs = [(a, b) for a, b in zip(truth, guesses) if a == label]
        correct = sum(a == b for a, b in pairs)
        result["per_class_recording_accuracy"][label] = dict(
            trials=len(pairs), correct=correct,
            recall=correct/len(pairs) if pairs else None,
            recall_95pct_wilson=wilson(correct, len(pairs)))
    result.update(recordings=len(trials), per_recording=detail,
                  accuracy_95pct_wilson=wilson(sum(a == b for a,b in zip(truth, guesses)), len(truth)),
                  window_metrics=metrics(win_truth, win_guess),
                  display_coverage=stable_accepted/stable_total,
                  display_accuracy_when_accepted=stable_correct/stable_accepted if stable_accepted else None,
                  prediction_ms_per_window=float(np.mean(timing)),
                  note="Recording-level primary metrics. Window metrics are correlated. Display scores use confidence/streak rule. Wilson interval assumes independent trials; repeated specimens/operators can violate this.")
    return result


def split_training_trials(trials):
    """Keep whole recordings and explicitly linked acquisition blocks together."""
    fitting, validation = [], []
    group_labels = {}
    for meta in trials:
        group = meta.get("split_group", meta["path"].name)
        group_labels.setdefault(group, set()).add(meta["label"])
    if any(len(labels) > 1 for labels in group_labels.values()):
        raise ValueError("A split group spans classes; use a session-level split for this dataset")
    for label in LABELS:
        items = [m for m in trials if m["label"] == label]
        if len(items) < 5:
            raise ValueError(f"Need at least 5 usable training recordings for {label}; aim for 30+")
        groups = {}
        for meta in items:
            groups.setdefault(meta.get("split_group", meta["path"].name), []).append(meta)
        if len(groups) < 2:
            raise ValueError(f"Need separate acquisition groups for {label} validation")
        ordered = sorted(groups, key=lambda g: hashlib.sha256(g.encode()).hexdigest())
        target = max(1, round(.2*len(items)))
        # Find a whole-group subset nearest 20% of recordings. This prevents
        # consecutive idle clips from a block leaking across the split.
        reachable = {0: ()}
        for group in ordered:
            for size, selected in list(reachable.items()):
                new_size = size+len(groups[group])
                if new_size not in reachable:
                    reachable[new_size] = (*selected, group)
        candidates = [size for size in reachable if 0 < size < len(items)]
        size = min(candidates, key=lambda size: (abs(size-target), size))
        held_groups = set(reachable[size])
        for group in ordered:
            (validation if group in held_groups else fitting).extend(groups[group])
    return fitting, validation


def train(root):
    if (Path(root)/"permanent_model.json").exists():
        raise ValueError("Permanent model is locked; retraining cannot replace it")
    if recordings(root, "test"):
        raise ValueError("This campaign has test data. Use a new data folder to train another model.")
    settings_path = Path(root)/"training_settings.json"
    class_multipliers = (json.loads(settings_path.read_text(encoding="utf-8")).get("class_multipliers", {})
                         if settings_path.exists() else {})
    if set(class_multipliers)-set(LABELS):
        raise ValueError("Unknown class in training multipliers")
    multipliers = {label: float(class_multipliers.get(label, 1.)) for label in LABELS}
    if any(value != 1 for value in multipliers.values()):
        raise ValueError("Final code uses equal class weights (1/1/1); biased settings are not supported")
    from training import train_protected
    return train_protected(root)


def load_latest(root):
    root = Path(root).resolve()
    lock_path = root/"permanent_model.json"
    pointer = root/"latest_model.txt"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None
    if lock is None and not pointer.exists():
        return None
    model_path = Path(lock["model_relative_path"]) if lock else Path(
        pointer.read_text(encoding="utf-8").strip())
    path = (root/model_path if not model_path.is_absolute() else model_path).resolve()
    if not path.is_relative_to((root/"models").resolve()):
        raise ValueError("Model must be inside this project's data/models directory")
    if path.suffix.lower() != ".npz":
        raise ValueError("Unsafe or legacy model format; only non-executable .npz models are supported")
    if lock and hashlib.sha256(path.read_bytes()).hexdigest() != lock["sha256"]:
        raise ValueError("Permanent model content changed; refusing to load it")
    bundle = load_bundle(path)
    if lock and bundle["model_id"] != lock["model_id"]:
        raise ValueError("Permanent model ID does not match the pinned version")
    if set(bundle["model"].classes_) != set(LABELS):
        raise ValueError("Model classes differ from the current idle/sandpaper/cardboard dataset; retrain")
    if any(value != 1 for value in bundle.get("class_multipliers", {}).values()):
        raise ValueError("Final code requires an unbiased model with equal class weights")
    if (bundle["feature_version"], bundle["window"], bundle["stride"], bundle["confidence"],
            bundle.get("idle_confidence", IDLE_CONFIDENCE), bundle["streak"]) != (
            FEATURE_VERSION, WINDOW, STRIDE, CONFIDENCE, IDLE_CONFIDENCE, STREAK):
        raise ValueError("Model settings differ from this application; retrain")
    return bundle


def test_model(root, bundle):
    trials = recordings(root, "test")
    overlap = set(bundle["training_hashes"]) & {m["sha256"] for m in trials}
    if overlap:
        raise ValueError("Test recordings duplicate training data")
    if any(not any(m["label"] == label for m in trials) for label in LABELS):
        raise ValueError("Record at least one usable test trial for every class")
    # Only recordings collected after freezing this model constitute this test set.
    if any(m["created_utc"] <= bundle["created_utc"] for m in trials):
        raise ValueError("Some test recordings predate this model. Use a new data folder for a new campaign; retain old results.")
    report = evaluate(bundle, trials)
    report.update(model_id=bundle["model_id"], created_utc=datetime.now(timezone.utc).isoformat())
    folder = Path(root)/"reports"
    folder.mkdir(exist_ok=True)
    path = folder/("test_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+".json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, path
