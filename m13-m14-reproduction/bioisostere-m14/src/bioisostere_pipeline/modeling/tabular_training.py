from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .metrics import (
    classification_metrics,
    probabilistic_classification_metrics,
    regression_metrics,
    validation_composite,
)
from .tabular_features import iter_slices, reverse_tabular_features, sha256_file


def load_tabular_cache(
    cache_directory: Path,
    *,
    verify_hashes: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    manifest_path = cache_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_partition_opened") is not False or manifest.get("test_labels_read") is not False:
        raise RuntimeError("表格缓存没有通过 test 未访问门禁")
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for partition in ("train", "validation"):
        record = manifest["partitions"][partition]
        partition_arrays: dict[str, np.ndarray] = {}
        for key in ("features", "delta", "class", "protein_index"):
            path = cache_directory / record[key]
            if verify_hashes and sha256_file(path) != record[f"{key}_sha256"]:
                raise RuntimeError(f"表格缓存文件 SHA-256 漂移：{path}")
            partition_arrays[key] = np.load(path, mmap_mode="r")
        rows = int(record["rows"])
        if any(len(array) != rows for array in partition_arrays.values()):
            raise RuntimeError(f"{partition} 表格缓存行数不一致")
        arrays[partition] = partition_arrays
    return manifest, arrays


def stratified_sample_indices(
    labels: Sequence[int],
    rows: int,
    *,
    seed: int,
    balanced: bool = False,
) -> np.ndarray:
    values = np.asarray(labels, dtype=np.int8)
    if rows <= 0 or rows >= len(values):
        return np.arange(len(values), dtype=np.int64)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(values, return_counts=True)
    if balanced:
        fractions = np.full(len(classes), 1.0 / len(classes))
    else:
        fractions = counts / counts.sum()
    requested = np.floor(rows * fractions).astype(int)
    requested = np.minimum(requested, counts)
    while requested.sum() < rows:
        capacity = counts - requested
        for index in np.argsort(-capacity):
            if requested.sum() >= rows:
                break
            if capacity[index] > 0:
                requested[index] += 1
    selected = []
    for label, count in zip(classes, requested):
        candidates = np.flatnonzero(values == label)
        selected.append(rng.choice(candidates, size=int(count), replace=False))
    result = np.concatenate(selected).astype(np.int64, copy=False)
    rng.shuffle(result)
    return result


def variance_feature_ranking(features: np.ndarray, indices: np.ndarray) -> np.ndarray:
    sample = np.asarray(features[indices], dtype=np.float32)
    variance = sample.var(axis=0, dtype=np.float64)
    return np.argsort(-variance, kind="stable").astype(np.int64)


def modality_balanced_feature_ranking(
    features: np.ndarray,
    indices: np.ndarray,
    specification: Mapping[str, Any],
) -> np.ndarray:
    """在每个语义特征块内按方差排序，再轮询交织各块。

    直接对 644 个特征按原始方差全局排序会偏向量纲较大的描述符，可能在
    TabPFN 的窄特征预算下完全丢掉蛋白序列或局部替换信息。这里的方差只在
    同一语义块内部比较，块间采用确定性轮询，因此任意足够宽的前缀都同时
    覆盖分子、片段、蛋白及交互特征；排序仍只读取训练集。
    """

    sample = np.asarray(features[indices], dtype=np.float32)
    slices = specification["slices"]
    block_rankings: list[np.ndarray] = []
    for start, stop in slices.values():
        block = sample[:, int(start) : int(stop)]
        variance = block.var(axis=0, dtype=np.float64)
        local = np.argsort(-variance, kind="stable") + int(start)
        block_rankings.append(local.astype(np.int64, copy=False))

    ranking: list[int] = []
    depth = 0
    while len(ranking) < sample.shape[1]:
        appended = False
        for block in block_rankings:
            if depth < len(block):
                ranking.append(int(block[depth]))
                appended = True
        if not appended:
            break
        depth += 1
    result = np.asarray(ranking, dtype=np.int64)
    if len(result) != sample.shape[1] or len(np.unique(result)) != sample.shape[1]:
        raise RuntimeError("模态均衡特征排序未形成完整排列")
    return result


def symmetric_predictions(
    regression_predict: Callable[[np.ndarray], np.ndarray],
    classification_predict_proba: Callable[[np.ndarray], np.ndarray],
    features: np.ndarray,
    specification: Mapping[str, Any],
    *,
    batch_rows: int = 65_536,
    feature_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    regression = np.empty(len(features), dtype=np.float32)
    probabilities = np.empty((len(features), 3), dtype=np.float32)
    for target in iter_slices(len(features), batch_rows):
        forward_full = np.asarray(features[target], dtype=np.float32)
        reverse_full = reverse_tabular_features(forward_full, specification)
        forward = forward_full if feature_indices is None else forward_full[:, feature_indices]
        reverse = reverse_full if feature_indices is None else reverse_full[:, feature_indices]
        forward_regression = np.asarray(regression_predict(forward), dtype=np.float32)
        reverse_regression = np.asarray(regression_predict(reverse), dtype=np.float32)
        forward_probability = np.asarray(classification_predict_proba(forward), dtype=np.float32)
        reverse_probability = np.asarray(classification_predict_proba(reverse), dtype=np.float32)
        regression[target] = 0.5 * (forward_regression - reverse_regression)
        probabilities[target] = 0.5 * (
            forward_probability + reverse_probability[:, [2, 1, 0]]
        )
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return regression, probabilities


def evaluate_predictions(
    regression_truth: Sequence[float],
    class_truth: Sequence[int],
    regression_prediction: Sequence[float],
    probabilities: np.ndarray,
) -> dict[str, Any]:
    regression = regression_metrics(regression_truth, regression_prediction)
    classification = classification_metrics(class_truth, np.asarray(probabilities).argmax(axis=1))
    probability = probabilistic_classification_metrics(class_truth, probabilities)
    metrics: dict[str, Any] = {
        "regression": regression,
        "classification": classification,
        "probabilistic_classification": probability,
    }
    metrics["validation_composite"] = validation_composite(metrics)
    return metrics
