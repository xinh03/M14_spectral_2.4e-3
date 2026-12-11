#!/usr/bin/env python3
"""LightGBM 多任务双模型：successive-halving 超参搜索、动力学与严格 validation。"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bioisostere_pipeline.modeling.tabular_features import sha256_file  # noqa: E402
from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    evaluate_predictions,
    load_tabular_cache,
    stratified_sample_indices,
    symmetric_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 活性变化模型超参搜索与训练")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--search-rows", type=int, default=250_000)
    parser.add_argument("--search-validation-rows", type=int, default=250_000)
    parser.add_argument("--trials-per-task", type=int, default=16)
    parser.add_argument("--promote-top", type=int, default=4)
    parser.add_argument("--promotion-rows", type=int, default=1_000_000)
    parser.add_argument("--final-rows", type=int, default=0, help="0 表示全部 train")
    parser.add_argument("--num-boost-round", type=int, default=3000)
    parser.add_argument("--early-stopping-rounds", type=int, default=150)
    parser.add_argument("--num-threads", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument("--prediction-batch-rows", type=int, default=65_536)
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args()


def sampled_data(arrays: dict[str, np.ndarray], indices: np.ndarray) -> tuple[np.ndarray, ...]:
    return (
        np.asarray(arrays["features"][indices], dtype=np.float32),
        np.asarray(arrays["delta"][indices], dtype=np.float32),
        np.asarray(arrays["class"][indices], dtype=np.int8),
    )


def suggest_parameters(trial: optuna.Trial, task: str, seed: int, threads: int) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "objective": "huber" if task == "regression" else "multiclass",
        "metric": "l2" if task == "regression" else "multi_logloss",
        "num_class": 3 if task == "classification" else None,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 256, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 6, 8, 10, 12, 16]),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 100, 20_000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.55, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.55, 1.0),
        "bagging_freq": 1,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 30.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 30.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [63, 127, 255]),
        "extra_trees": trial.suggest_categorical("extra_trees", [False, True]),
        "verbosity": -1,
        "seed": seed,
        "feature_fraction_seed": seed + 1,
        "bagging_seed": seed + 2,
        "data_random_seed": seed + 3,
        "num_threads": threads,
        "force_col_wise": True,
    }
    if task == "classification":
        parameters["class_weight"] = None
    return {key: value for key, value in parameters.items() if value is not None}


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(np.int64), minlength=3).astype(np.float64)
    weights = counts.sum() / (3.0 * counts)
    weights = np.minimum(weights, 10.0)
    weights /= weights.mean()
    return weights[labels.astype(np.int64)].astype(np.float32)


def fit_one(
    task: str,
    parameters: dict[str, Any],
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    rounds: int,
    stopping_rounds: int,
) -> tuple[lgb.Booster, dict[str, Any]]:
    x_train, y_reg_train, y_cls_train = train
    x_valid, y_reg_valid, y_cls_valid = validation
    label_train = y_reg_train if task == "regression" else y_cls_train
    label_valid = y_reg_valid if task == "regression" else y_cls_valid
    weights = None if task == "regression" else class_weights(y_cls_train)
    train_set = lgb.Dataset(x_train, label=label_train, weight=weights, free_raw_data=True)
    valid_set = lgb.Dataset(x_valid, label=label_valid, reference=train_set, free_raw_data=True)
    history: dict[str, Any] = {}
    started = time.monotonic()
    booster = lgb.train(
        parameters,
        train_set,
        num_boost_round=rounds,
        valid_sets=[train_set, valid_set],
        valid_names=["train", "validation"],
        callbacks=[
            lgb.early_stopping(stopping_rounds, first_metric_only=True, verbose=False),
            lgb.record_evaluation(history),
        ],
    )
    prediction = booster.predict(x_valid, num_iteration=booster.best_iteration)
    if task == "regression":
        from sklearn.metrics import r2_score

        score = float(r2_score(y_reg_valid, prediction))
        auxiliary = {"r2": score}
    else:
        from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

        predicted = np.asarray(prediction).argmax(axis=1)
        macro_f1 = float(f1_score(y_cls_valid, predicted, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_cls_valid, predicted))
        mcc = float(matthews_corrcoef(y_cls_valid, predicted))
        score = 0.4 * macro_f1 + 0.3 * balanced + 0.3 * mcc
        auxiliary = {
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced,
            "mcc": mcc,
        }
    return booster, {
        "score": score,
        "auxiliary": auxiliary,
        "best_iteration": int(booster.best_iteration),
        "seconds": time.monotonic() - started,
        "history": history,
    }


def search_task(
    task: str,
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    args: argparse.Namespace,
    output: Path,
) -> tuple[list[dict[str, Any]], optuna.Study]:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed + (0 if task == "regression" else 1000)),
    )
    records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_parameters(trial, task, args.seed + trial.number, args.num_threads)
        _, result = fit_one(
            task,
            params,
            train,
            validation,
            rounds=args.num_boost_round,
            stopping_rounds=args.early_stopping_rounds,
        )
        record = {"trial": trial.number, "parameters": params, **result}
        records.append(record)
        (output / f"{task}_search_trials.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return float(result["score"])

    study.optimize(objective, n_trials=args.trials_per_task, gc_after_trial=True)
    return sorted(records, key=lambda item: item["score"], reverse=True), study


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    train_indices = stratified_sample_indices(
        arrays["train"]["class"], args.search_rows, seed=args.seed
    )
    validation_indices = stratified_sample_indices(
        arrays["validation"]["class"], args.search_validation_rows, seed=args.seed + 1
    )
    search_train = sampled_data(arrays["train"], train_indices)
    search_validation = sampled_data(arrays["validation"], validation_indices)

    search_records: dict[str, list[dict[str, Any]]] = {}
    best_parameters: dict[str, dict[str, Any]] = {}
    for task in ("regression", "classification"):
        records, study = search_task(task, search_train, search_validation, args, args.output_dir)
        search_records[task] = records
        top = records[: max(1, args.promote_top)]
        promotion_indices = stratified_sample_indices(
            arrays["train"]["class"], args.promotion_rows, seed=args.seed + 10
        )
        promotion_train = sampled_data(arrays["train"], promotion_indices)
        promotion_records = []
        for rank, record in enumerate(top):
            booster, result = fit_one(
                task,
                record["parameters"],
                promotion_train,
                search_validation,
                rounds=args.num_boost_round,
                stopping_rounds=args.early_stopping_rounds,
            )
            promotion_record = {
                "search_rank": rank + 1,
                "source_trial": record["trial"],
                "parameters": record["parameters"],
                **result,
            }
            promotion_records.append(promotion_record)
            booster.save_model(str(args.output_dir / f"{task}_promotion_{rank + 1}.txt"))
        promotion_records.sort(key=lambda item: item["score"], reverse=True)
        (args.output_dir / f"{task}_promotion.json").write_text(
            json.dumps(promotion_records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        best_parameters[task] = promotion_records[0]["parameters"]

    full_train_rows = len(arrays["train"]["class"])
    final_rows = full_train_rows if args.final_rows <= 0 else min(args.final_rows, full_train_rows)
    if final_rows == full_train_rows:
        final_train = (
            arrays["train"]["features"],
            np.asarray(arrays["train"]["delta"], dtype=np.float32),
            np.asarray(arrays["train"]["class"], dtype=np.int8),
        )
    else:
        final_indices = stratified_sample_indices(
            arrays["train"]["class"], final_rows, seed=args.seed + 20
        )
        final_train = sampled_data(arrays["train"], final_indices)
    full_validation = (
        arrays["validation"]["features"],
        np.asarray(arrays["validation"]["delta"], dtype=np.float32),
        np.asarray(arrays["validation"]["class"], dtype=np.int8),
    )
    models: dict[str, lgb.Booster] = {}
    final_dynamics: dict[str, Any] = {}
    for task in ("regression", "classification"):
        booster, dynamics = fit_one(
            task,
            best_parameters[task],
            final_train,
            full_validation,
            rounds=args.num_boost_round,
            stopping_rounds=args.early_stopping_rounds,
        )
        model_path = args.output_dir / f"lightgbm_{task}.txt"
        booster.save_model(str(model_path), num_iteration=booster.best_iteration)
        models[task] = booster
        final_dynamics[task] = {
            **dynamics,
            "model": model_path.name,
            "model_sha256": sha256_file(model_path),
        }
    specification = manifest["feature_specification"]
    regression_prediction, probabilities = symmetric_predictions(
        lambda x: models["regression"].predict(x, num_iteration=models["regression"].best_iteration),
        lambda x: models["classification"].predict(
            x, num_iteration=models["classification"].best_iteration
        ),
        arrays["validation"]["features"],
        specification,
        batch_rows=args.prediction_batch_rows,
    )
    metrics = evaluate_predictions(
        arrays["validation"]["delta"],
        arrays["validation"]["class"],
        regression_prediction,
        probabilities,
    )
    np.savez_compressed(
        args.output_dir / "validation_predictions.npz",
        regression=regression_prediction,
        probabilities=probabilities.astype(np.float16),
    )
    result = {
        "schema_version": "1.0.0",
        "architecture": "lightgbm_direction_symmetrized_dual_head",
        "library_version": lgb.__version__,
        "feature_cache": str(args.feature_cache.resolve()),
        "feature_cache_manifest_sha256": sha256_file(args.feature_cache / "manifest.json"),
        "search_contract": vars(args) | {"feature_cache": str(args.feature_cache), "output_dir": str(args.output_dir)},
        "search_rows": len(train_indices),
        "search_validation_rows": len(validation_indices),
        "promotion_rows": min(args.promotion_rows, len(arrays["train"]["class"])),
        "final_train_rows": final_rows,
        "best_parameters": best_parameters,
        "final_dynamics": final_dynamics,
        "validation_metrics": metrics,
        "directional_symmetrization": "reg=0.5*(forward-reverse); prob=0.5*(forward+swap(reverse))",
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    with (args.output_dir / "result.pkl").open("wb") as handle:
        pickle.dump(result, handle)
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
