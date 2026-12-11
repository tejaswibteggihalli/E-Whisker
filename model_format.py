"""Non-executable NumPy archive format for random-forest inference bundles."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_METADATA_BYTES = 4 * 1024 * 1024
MAX_TREES = 1000
MAX_NODES = 8192
MAX_FEATURES = 4096
MAX_CLASSES = 32
MAX_DEPTH = 64

ARRAYS = {
    "metadata",
    "children_left",
    "children_right",
    "feature",
    "threshold",
    "values",
    "node_counts",
    "feature_importances",
}


class SafeRandomForest:
    def __init__(self, arrays, classes, n_features, max_depth):
        self.children_left = arrays["children_left"]
        self.children_right = arrays["children_right"]
        self.feature = arrays["feature"]
        self.threshold = arrays["threshold"]
        self.values = arrays["values"]
        self.node_counts = arrays["node_counts"]
        self.classes_ = np.asarray(classes, dtype=str)
        self.feature_importances_ = arrays["feature_importances"]
        self.n_features_in_ = n_features
        self.max_depth = max_depth
        self.n_estimators = len(self.node_counts)
        self.class_weight = None

    def predict_proba(self, samples):
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected a two-dimensional array with {self.n_features_in_} features")
        if not np.isfinite(samples).all():
            raise ValueError("Prediction input must contain only finite values")
        n_samples = len(samples)
        if not n_samples:
            return np.empty((0, len(self.classes_)), dtype=np.float64)

        tree_ids = np.arange(self.n_estimators, dtype=np.int32)[:, None]
        nodes = np.zeros((self.n_estimators, n_samples), dtype=np.int32)
        sample_matrix = np.broadcast_to(
            samples[None, :, :], (self.n_estimators, n_samples, self.n_features_in_))
        for _ in range(self.max_depth):
            current_feature = self.feature[tree_ids, nodes]
            left = self.children_left[tree_ids, nodes]
            active = left >= 0
            if not active.any():
                break
            selected = np.take_along_axis(
                sample_matrix, np.maximum(current_feature, 0)[:, :, None], axis=2)[:, :, 0]
            threshold = self.threshold[tree_ids, nodes]
            right = self.children_right[tree_ids, nodes]
            next_nodes = np.where(selected <= threshold, left, right)
            nodes = np.where(active, next_nodes, nodes)

        leaf_values = self.values[tree_ids, nodes, :]
        totals = leaf_values.sum(axis=2, keepdims=True)
        probabilities = leaf_values / totals
        return probabilities.mean(axis=0)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported model metadata value: {type(value).__name__}")


def save_bundle(path, bundle):
    model = bundle["model"]
    estimators = getattr(model, "estimators_", None)
    if not estimators:
        raise ValueError("Only a fitted random forest can be saved")
    classes = [str(label) for label in model.classes_]
    n_features = int(model.n_features_in_)
    n_trees = len(estimators)
    node_counts = np.asarray([tree.tree_.node_count for tree in estimators], dtype=np.int32)
    if (not 1 <= n_trees <= MAX_TREES or
            not 1 <= n_features <= MAX_FEATURES or
            len(classes) < 2 or len(classes) > MAX_CLASSES or
            len(set(classes)) != len(classes)):
        raise ValueError("Random-forest dimensions are outside the supported limits")
    max_nodes = int(node_counts.max())
    max_depth = max(int(estimator.tree_.max_depth) for estimator in estimators)
    if max_nodes > MAX_NODES or max_depth > MAX_DEPTH:
        raise ValueError("Random-forest tree is outside the supported limits")

    shape = (n_trees, max_nodes)
    children_left = np.full(shape, -1, dtype=np.int32)
    children_right = np.full(shape, -1, dtype=np.int32)
    feature = np.full(shape, -2, dtype=np.int32)
    threshold = np.zeros(shape, dtype=np.float64)
    values = np.zeros((n_trees, max_nodes, len(classes)), dtype=np.float64)

    for index, estimator in enumerate(estimators):
        tree = estimator.tree_
        count = int(tree.node_count)
        if tree.value.shape[1:] != (1, len(classes)):
            raise ValueError("Unsupported random-forest output dimensions")
        children_left[index, :count] = tree.children_left
        children_right[index, :count] = tree.children_right
        feature[index, :count] = tree.feature
        threshold[index, :count] = tree.threshold
        values[index, :count] = tree.value[:, 0, :]

    metadata = {key: value for key, value in bundle.items() if key != "model"}
    metadata.update(
        model_format_version=FORMAT_VERSION,
        forest_classes=classes,
        forest_n_features=n_features,
        forest_max_depth=max_depth,
    )
    metadata_bytes = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False,
        default=_json_default).encode("utf-8")
    if len(metadata_bytes) > MAX_METADATA_BYTES:
        raise ValueError("Model metadata exceeds the supported size")

    arrays = dict(
        metadata=np.frombuffer(metadata_bytes, dtype=np.uint8),
        children_left=children_left,
        children_right=children_right,
        feature=feature,
        threshold=threshold,
        values=values,
        node_counts=node_counts,
        feature_importances=np.asarray(model.feature_importances_, dtype=np.float64),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        if temporary.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("Serialized model exceeds the supported size")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_arrays(arrays, metadata):
    classes = metadata.get("forest_classes")
    n_features = metadata.get("forest_n_features")
    max_depth = metadata.get("forest_max_depth")
    if (metadata.get("model_format_version") != FORMAT_VERSION or
            not isinstance(classes, list) or not 2 <= len(classes) <= MAX_CLASSES or
            any(not isinstance(label, str) for label in classes) or
            len(set(classes)) != len(classes) or
            not isinstance(n_features, int) or not 1 <= n_features <= MAX_FEATURES or
            not isinstance(max_depth, int) or not 0 <= max_depth <= MAX_DEPTH):
        raise ValueError("Invalid safe-model metadata")

    left = arrays["children_left"]
    right = arrays["children_right"]
    feature = arrays["feature"]
    threshold = arrays["threshold"]
    values = arrays["values"]
    node_counts = arrays["node_counts"]
    importances = arrays["feature_importances"]
    if (left.dtype != np.int32 or right.dtype != np.int32 or
            feature.dtype != np.int32 or node_counts.dtype != np.int32 or
            threshold.dtype != np.float64 or values.dtype != np.float64 or
            importances.dtype != np.float64):
        raise ValueError("Invalid safe-model array types")
    if (left.ndim != 2 or left.shape != right.shape or left.shape != feature.shape or
            left.shape != threshold.shape or left.shape[0] != len(node_counts) or
            not 1 <= len(node_counts) <= MAX_TREES or
            not 1 <= left.shape[1] <= MAX_NODES or
            values.shape != (*left.shape, len(classes)) or
            importances.shape != (n_features,)):
        raise ValueError("Invalid safe-model array dimensions")
    if (np.any(node_counts < 1) or np.any(node_counts > left.shape[1]) or
            not np.isfinite(threshold).all() or not np.isfinite(values).all() or
            np.any(values < 0) or not np.isfinite(importances).all() or
            np.any(importances < 0)):
        raise ValueError("Invalid safe-model numeric data")

    positions = np.arange(left.shape[1], dtype=np.int32)[None, :]
    active_nodes = positions < node_counts[:, None]
    leaves = (left == -1) & (right == -1)
    branches = (left >= 0) & (right >= 0)
    if np.any(active_nodes & ~(leaves | branches)):
        raise ValueError("Invalid safe-model tree node")
    if np.any(active_nodes & leaves & (feature != -2)):
        raise ValueError("Invalid safe-model leaf feature")
    if np.any(active_nodes & branches & ((feature < 0) | (feature >= n_features))):
        raise ValueError("Invalid safe-model branch feature")
    invalid_child = branches & (
        (left <= positions) | (right <= positions) |
        (left >= node_counts[:, None]) | (right >= node_counts[:, None]))
    if np.any(active_nodes & invalid_child):
        raise ValueError("Invalid safe-model child index")
    if np.any(values[active_nodes].sum(axis=1) <= 0):
        raise ValueError("Safe-model node has no class probabilities")

    depths = np.zeros(left.shape, dtype=np.int32)
    rows = np.arange(len(node_counts))
    for node in range(left.shape[1]):
        has_node = node < node_counts
        branch_rows = rows[has_node & (left[:, node] >= 0)]
        if len(branch_rows):
            depths[branch_rows, left[branch_rows, node]] = depths[branch_rows, node] + 1
            depths[branch_rows, right[branch_rows, node]] = depths[branch_rows, node] + 1
    actual_depth = int(depths[active_nodes].max())
    if actual_depth != max_depth:
        raise ValueError("Safe-model tree depth does not match its metadata")
    return classes, n_features, max_depth


def load_bundle(path):
    path = Path(path)
    try:
        if path.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("Model archive exceeds the supported size")
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            expected_names = {f"{name}.npy" for name in ARRAYS}
            if (len(entries) != len(expected_names) or
                    {entry.filename for entry in entries} != expected_names or
                    sum(entry.file_size for entry in entries) > MAX_UNCOMPRESSED_BYTES or
                    any(entry.file_size > MAX_METADATA_BYTES for entry in entries
                        if entry.filename == "metadata.npy")):
                raise ValueError("Invalid safe-model archive contents")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.array(archive[name], copy=True) for name in ARRAYS}
    except (OSError, zipfile.BadZipFile, EOFError) as error:
        raise ValueError("Cannot read safe-model archive") from error

    metadata_array = arrays.pop("metadata")
    if metadata_array.dtype != np.uint8 or metadata_array.ndim != 1:
        raise ValueError("Invalid safe-model metadata encoding")
    try:
        metadata = json.loads(metadata_array.tobytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid safe-model metadata") from error
    if not isinstance(metadata, dict):
        raise ValueError("Invalid safe-model metadata")
    classes, n_features, max_depth = _validate_arrays(arrays, metadata)
    for key in ("model_format_version", "forest_classes", "forest_n_features", "forest_max_depth"):
        metadata.pop(key)
    metadata["model"] = SafeRandomForest(arrays, classes, n_features, max_depth)
    return metadata
