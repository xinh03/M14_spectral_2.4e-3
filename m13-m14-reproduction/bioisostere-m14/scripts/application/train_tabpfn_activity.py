#!/usr/bin/env python3
"""TabPFN 上下文规模/特征宽度/推理预算搜索与严格 validation。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.model_loading import save_fitted_tabpfn_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bioisostere_pipeline.modeling.metrics import (  # noqa: E402
    classification_metrics,
    probabilistic_classification_metrics,
    regression_metrics,
)
from bioisostere_pipeline.modeling.tabular_features import (  # noqa: E402
    iter_slices,
    reverse_tabular_features,
    sha256_file,
)
from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    load_tabular_cache,
    modality_balanced_feature_ranking,
    stratified_sample_indices,
)


def comma_ints(value: str) -> list[int]:
    result = [int(item) for item in value.split(",") if item]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("必须提供逗号分隔的正整数")
    return result


def comma_floats(value: str) -> list[float]:
    result = [float(item) for item in value.split(",") if item]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("必须提供逗号分隔的正数")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TabPFN 活性变化模型系统搜索")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("regression", "classification"), required=True)
    parser.add_argument("--model-version", choices=("v2", "v2.5", "v2.6", "v3"), default="v2")
    parser.add_argument("--context-sizes", type=comma_ints, default=[2_000, 5_000, 10_000])
    parser.add_argument("--feature-widths", type=comma_ints, default=[128, 256, 500])
    parser.add_argument("--n-estimators", type=comma_ints, default=[4, 8, 16])
    parser.add_argument("--temperatures", type=comma_floats, default=[0.7, 0.9, 1.1])
    parser.add_argument("--ensemble-seeds", type=comma_ints, default=[20260806, 20260807, 20260808])
    parser.add_argument("--ranking-rows", type=int, default=100_000)
    parser.add_argument("--search-validation-rows", type=int, default=20_000)
    parser.add_argument("--final-validation-rows", type=int, default=100_000)
    parser.add_argument("--prediction-batch-rows", type=int, default=8_192)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fit-mode", choices=("low_memory", "fit_preprocessors", "fit_with_cache"), default="fit_with_cache")
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args()


VERSIONS = {
    "v2": ModelVersion.V2,
    "v2.5": ModelVersion.V2_5,
    "v2.6": ModelVersion.V2_6,
    "v3": ModelVersion.V3,
}


def create_model(
    task: str,
    version: str,
    *,
    n_estimators: int,
    temperature: float,
    seed: int,
    device: str,
    fit_mode: str,
    balance_probabilities: bool = False,
    average_before_softmax: bool = False,
):
    common = {
        "n_estimators": n_estimators,
        "auto_scale_n_estimators": False,
        "softmax_temperature": temperature,
        "random_state": seed,
        "device": device,
        "fit_mode": fit_mode,
        "memory_saving_mode": "auto",
        "keep_cache_on_device": True,
        "n_preprocessing_jobs": 1,
        "show_progress_bar": False,
    }
    if task == "classification":
        return TabPFNClassifier.create_default_for_version(
            VERSIONS[version],
            balance_probabilities=balance_probabilities,
            average_before_softmax=average_before_softmax,
            **common,
        )
    return TabPFNRegressor.create_default_for_version(
        VERSIONS[version], average_before_softmax=average_before_softmax, **common
    )


def task_score(task: str, truth: np.ndarray, prediction: np.ndarray) -> tuple[float, dict[str, Any]]:
    if task == "regression":
        metrics = regression_metrics(truth, prediction)
        return float(metrics["r2"]), metrics
    probabilities = np.asarray(prediction, dtype=np.float64)
    metrics = classification_metrics(truth, probabilities.argmax(axis=1))
    metrics["probability"] = probabilistic_classification_metrics(truth, probabilities)
    score = 0.4 * metrics["macro_f1"] + 0.3 * metrics["balanced_accuracy"] + 0.3 * metrics["mcc"]
    return float(score), metrics


def fit_predict(
    task: str,
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    validation_features: np.ndarray,
    validation_truth: np.ndarray,
    feature_indices: np.ndarray,
    specification: dict[str, Any],
    *,
    batch_rows: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.monotonic()
    model.fit(x_train, y_train)
    fit_seconds = time.monotonic() - started
    if task == "regression":
        prediction = np.empty(len(validation_features), dtype=np.float32)
    else:
        prediction = np.empty((len(validation_features), 3), dtype=np.float32)
    predict_started = time.monotonic()
    for target in iter_slices(len(validation_features), batch_rows):
        forward_full = np.asarray(validation_features[target], dtype=np.float32)
        reverse_full = reverse_tabular_features(forward_full, specification)
        forward = forward_full[:, feature_indices]
        reverse = reverse_full[:, feature_indices]
        if task == "regression":
            forward_prediction = np.asarray(model.predict(forward), dtype=np.float32)
            reverse_prediction = np.asarray(model.predict(reverse), dtype=np.float32)
            prediction[target] = 0.5 * (forward_prediction - reverse_prediction)
        else:
            forward_probability = np.asarray(model.predict_proba(forward), dtype=np.float32)
            reverse_probability = np.asarray(model.predict_proba(reverse), dtype=np.float32)
            prediction[target] = 0.5 * (
                forward_probability + reverse_probability[:, [2, 1, 0]]
            )
    if task == "classification":
        prediction /= prediction.sum(axis=1, keepdims=True)
    score, metrics = task_score(task, validation_truth, prediction)
    return prediction, {
        "score": score,
        "metrics": metrics,
        "fit_seconds": fit_seconds,
        "predict_seconds": time.monotonic() - predict_started,
    }


def context_indices(labels: np.ndarray, rows: int, *, task: str, seed: int) -> np.ndarray:
    return stratified_sample_indices(
        labels, rows, seed=seed, balanced=task == "classification"
    )


def run_candidate(
    *,
    task: str,
    version: str,
    context_rows: int,
    feature_width: int,
    n_estimators: int,
    temperature: float,
    seed: int,
    balance_probabilities: bool,
    average_before_softmax: bool,
    arrays: dict[str, dict[str, np.ndarray]],
    validation_indices: np.ndarray,
    ranking: np.ndarray,
    specification: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], np.ndarray, Any, np.ndarray]:
    selected_features = ranking[:feature_width]
    selected_rows = context_indices(
        arrays["train"]["class"], context_rows, task=task, seed=seed
    )
    x_train = np.asarray(
        arrays["train"]["features"][selected_rows][:, selected_features], dtype=np.float32
    )
    truth_key = "delta" if task == "regression" else "class"
    y_train = np.asarray(arrays["train"][truth_key][selected_rows])
    validation_features = arrays["validation"]["features"][validation_indices]
    validation_truth = np.asarray(arrays["validation"][truth_key][validation_indices])
    model = create_model(
        task,
        version,
        n_estimators=n_estimators,
        temperature=temperature,
        seed=seed,
        device=args.device,
        fit_mode=args.fit_mode,
        balance_probabilities=balance_probabilities,
        average_before_softmax=average_before_softmax,
    )
    prediction, result = fit_predict(
        task,
        model,
        x_train,
        y_train,
        validation_features,
        validation_truth,
        selected_features,
        specification,
        batch_rows=args.prediction_batch_rows,
    )
    record = {
        "task": task,
        "model_version": version,
        "context_rows": len(selected_rows),
        "feature_width": len(selected_features),
        "n_estimators": n_estimators,
        "softmax_temperature": temperature,
        "seed": seed,
        "balance_probabilities": balance_probabilities,
        "average_before_softmax": average_before_softmax,
        **result,
    }
    return record, prediction, model, selected_features


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    maximum_features = arrays["train"]["features"].shape[1]
    feature_widths = sorted(set(min(value, maximum_features) for value in args.feature_widths))
    if args.model_version == "v2" and (max(args.context_sizes) > 10_000 or max(feature_widths) > 500):
        raise RuntimeError("官方 TabPFNv2 合同限制为不超过 10,000 rows × 500 features")
    ranking_indices = stratified_sample_indices(
        arrays["train"]["class"], args.ranking_rows, seed=args.seed + 1
    )
    specification = manifest["feature_specification"]
    ranking = modality_balanced_feature_ranking(
        arrays["train"]["features"], ranking_indices, specification
    )
    np.save(args.output_dir / "feature_ranking.npy", ranking)
    search_validation_indices = stratified_sample_indices(
        arrays["validation"]["class"], args.search_validation_rows, seed=args.seed + 2
    )
    records: list[dict[str, Any]] = []

    def persist() -> None:
        (args.output_dir / "search_dynamics.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    # 阶段 1：上下文样本规模曲线。
    baseline_width = min(feature_widths)
    baseline_estimators = min(args.n_estimators)
    for context_rows in sorted(set(args.context_sizes)):
        record, _, _, _ = run_candidate(
            task=args.task,
            version=args.model_version,
            context_rows=context_rows,
            feature_width=baseline_width,
            n_estimators=baseline_estimators,
            temperature=0.9,
            seed=args.seed,
            balance_probabilities=False,
            average_before_softmax=False,
            arrays=arrays,
            validation_indices=search_validation_indices,
            ranking=ranking,
            specification=specification,
            args=args,
        )
        record["stage"] = "context_scaling"
        records.append(record)
        persist()
    best_context = max(
        (item for item in records if item["stage"] == "context_scaling"),
        key=lambda item: item["score"],
    )["context_rows"]

    # 阶段 2：在最佳上下文规模上搜索特征宽度。
    for width in feature_widths:
        if width == baseline_width:
            continue
        record, _, _, _ = run_candidate(
            task=args.task,
            version=args.model_version,
            context_rows=best_context,
            feature_width=width,
            n_estimators=baseline_estimators,
            temperature=0.9,
            seed=args.seed,
            balance_probabilities=False,
            average_before_softmax=False,
            arrays=arrays,
            validation_indices=search_validation_indices,
            ranking=ranking,
            specification=specification,
            args=args,
        )
        record["stage"] = "feature_scaling"
        records.append(record)
        persist()
    compatible = [
        item
        for item in records
        if item["context_rows"] == best_context and item["feature_width"] in feature_widths
    ]
    best_width = max(compatible, key=lambda item: item["score"])["feature_width"]

    # 阶段 3：推理 ensemble、温度和分类概率策略。
    probability_options = [(False, False)]
    if args.task == "classification":
        probability_options += [(True, False), (False, True)]
    for estimators in sorted(set(args.n_estimators)):
        for temperature in sorted(set(args.temperatures)):
            for balance, average_before in probability_options:
                if estimators == baseline_estimators and temperature == 0.9 and not balance and not average_before:
                    continue
                record, _, _, _ = run_candidate(
                    task=args.task,
                    version=args.model_version,
                    context_rows=best_context,
                    feature_width=best_width,
                    n_estimators=estimators,
                    temperature=temperature,
                    seed=args.seed,
                    balance_probabilities=balance,
                    average_before_softmax=average_before,
                    arrays=arrays,
                    validation_indices=search_validation_indices,
                    ranking=ranking,
                    specification=specification,
                    args=args,
                )
                record["stage"] = "inference_budget_search"
                records.append(record)
                persist()

    best = max(records, key=lambda item: item["score"])
    final_validation_indices = stratified_sample_indices(
        arrays["validation"]["class"], args.final_validation_rows, seed=args.seed + 3
    )
    ensemble_predictions = []
    seed_records = []
    final_model = None
    final_features = None
    for seed in args.ensemble_seeds:
        record, prediction, model, selected_features = run_candidate(
            task=args.task,
            version=args.model_version,
            context_rows=best["context_rows"],
            feature_width=best["feature_width"],
            n_estimators=best["n_estimators"],
            temperature=best["softmax_temperature"],
            seed=seed,
            balance_probabilities=best["balance_probabilities"],
            average_before_softmax=best["average_before_softmax"],
            arrays=arrays,
            validation_indices=final_validation_indices,
            ranking=ranking,
            specification=specification,
            args=args,
        )
        record["stage"] = "final_seed"
        seed_records.append(record)
        ensemble_predictions.append(prediction)
        final_model = model
        final_features = selected_features
    ensemble = np.mean(np.stack(ensemble_predictions), axis=0)
    truth_key = "delta" if args.task == "regression" else "class"
    truth = np.asarray(arrays["validation"][truth_key][final_validation_indices])
    ensemble_score, ensemble_metrics = task_score(args.task, truth, ensemble)
    np.save(args.output_dir / "selected_feature_indices.npy", final_features)
    np.save(args.output_dir / "final_validation_indices.npy", final_validation_indices)
    np.save(args.output_dir / "ensemble_validation_prediction.npy", ensemble.astype(np.float32))
    model_path = args.output_dir / f"tabpfn_{args.task}.tabpfn_fit"
    save_error = None
    try:
        save_fitted_tabpfn_model(final_model, model_path)
    except Exception as exc:  # 结果仍可由冻结配置重建；显式记录保存失败。
        save_error = f"{type(exc).__name__}: {exc}"
    cache_value = os.environ.get("TABPFN_MODEL_CACHE_DIR")
    cache_artifacts = []
    if cache_value:
        cache_directory = Path(cache_value)
        for checkpoint in sorted(cache_directory.glob("*.ckpt")):
            cache_artifacts.append(
                {
                    "path": str(checkpoint.resolve()),
                    "bytes": checkpoint.stat().st_size,
                    "sha256": sha256_file(checkpoint),
                }
            )
    result = {
        "schema_version": "1.0.0",
        "architecture": f"tabpfn_{args.model_version}_direction_symmetrized",
        "task": args.task,
        "library_version": __import__("tabpfn").__version__,
        "torch_version": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(torch.device(args.device)) if torch.cuda.is_available() else None,
        "model_cache_directory": cache_value,
        "checkpoint_artifacts": cache_artifacts,
        "feature_cache": str(args.feature_cache.resolve()),
        "feature_cache_manifest_sha256": sha256_file(args.feature_cache / "manifest.json"),
        "search_contract": vars(args) | {"feature_cache": str(args.feature_cache), "output_dir": str(args.output_dir)},
        "feature_ranking_method": "within_block_variance_then_semantic_block_round_robin_train_only",
        "search_records": records,
        "selected_configuration": best,
        "final_seed_records": seed_records,
        "ensemble_score": ensemble_score,
        "ensemble_metrics": ensemble_metrics,
        "final_validation_rows": len(final_validation_indices),
        "saved_model": model_path.name if model_path.exists() else None,
        "save_error": save_error,
        "directional_symmetrization": "reg=0.5*(forward-reverse); prob=0.5*(forward+swap(reverse))",
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({"score": ensemble_score, "metrics": ensemble_metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
