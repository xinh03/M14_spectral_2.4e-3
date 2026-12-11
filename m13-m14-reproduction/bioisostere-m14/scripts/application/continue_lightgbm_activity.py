#!/usr/bin/env python3
"""从全量 LightGBM 最佳树继续训练，补足触顶模型的早停观察窗。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.application.train_lightgbm_activity import class_weights  # noqa: E402
from bioisostere_pipeline.modeling.tabular_features import sha256_file  # noqa: E402
from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    evaluate_predictions,
    load_tabular_cache,
    symmetric_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 全量模型追加训练")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", default="regression,classification")
    parser.add_argument("--regression-extra-rounds", type=int, default=1_000)
    parser.add_argument("--classification-extra-rounds", type=int, default=1_500)
    parser.add_argument("--early-stopping-rounds", type=int, default=300)
    parser.add_argument("--prediction-batch-rows", type=int, default=65_536)
    parser.add_argument("--skip-hash-verification", action="store_true")
    args = parser.parse_args()
    args.tasks = [item for item in args.tasks.split(",") if item]
    if not set(args.tasks) <= {"regression", "classification"}:
        parser.error("--tasks 只能包含 regression,classification")
    return args


def continuation_score(task: str, truth: np.ndarray, prediction: np.ndarray) -> tuple[float, dict[str, float]]:
    if task == "regression":
        from sklearn.metrics import r2_score

        score = float(r2_score(truth, prediction))
        return score, {"r2": score}
    from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

    predicted = prediction.argmax(axis=1)
    auxiliary = {
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "mcc": float(matthews_corrcoef(truth, predicted)),
    }
    score = 0.4 * auxiliary["macro_f1"] + 0.3 * auxiliary["balanced_accuracy"] + 0.3 * auxiliary["mcc"]
    return score, auxiliary


def continue_one(
    task: str,
    parameters: dict[str, Any],
    base_model: Path,
    train: tuple[np.ndarray, np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    extra_rounds: int,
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
        num_boost_round=extra_rounds,
        init_model=str(base_model),
        valid_sets=[train_set, valid_set],
        valid_names=["train", "validation"],
        callbacks=[
            lgb.early_stopping(stopping_rounds, first_metric_only=True, verbose=False),
            lgb.record_evaluation(history),
        ],
    )
    prediction = booster.predict(x_valid, num_iteration=booster.best_iteration)
    score, auxiliary = continuation_score(task, label_valid, np.asarray(prediction))
    base_iterations = lgb.Booster(model_file=str(base_model)).current_iteration()
    return booster, {
        "score": score,
        "auxiliary": auxiliary,
        "base_iteration": int(base_iterations),
        "best_iteration_total": int(booster.best_iteration),
        "new_best_rounds": int(booster.best_iteration - base_iterations),
        "extra_round_cap": int(extra_rounds),
        "recorded_extra_rounds": len(next(iter(history["validation"].values()))),
        "seconds": time.monotonic() - started,
        "history": history,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    base_result_path = args.base_dir / "result.json"
    base_result = json.loads(base_result_path.read_text(encoding="utf-8"))
    manifest, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    train = (
        arrays["train"]["features"],
        np.asarray(arrays["train"]["delta"], dtype=np.float32),
        np.asarray(arrays["train"]["class"], dtype=np.int8),
    )
    validation = (
        arrays["validation"]["features"],
        np.asarray(arrays["validation"]["delta"], dtype=np.float32),
        np.asarray(arrays["validation"]["class"], dtype=np.int8),
    )
    extra_caps = {
        "regression": args.regression_extra_rounds,
        "classification": args.classification_extra_rounds,
    }
    models: dict[str, lgb.Booster] = {}
    continuation: dict[str, Any] = {}
    for task in ("regression", "classification"):
        source = args.base_dir / base_result["final_dynamics"][task]["model"]
        destination = args.output_dir / f"lightgbm_{task}.txt"
        if task in args.tasks:
            booster, dynamics = continue_one(
                task,
                base_result["chosen_selection_records"][task]["parameters"],
                source,
                train,
                validation,
                extra_rounds=extra_caps[task],
                stopping_rounds=args.early_stopping_rounds,
            )
            booster.save_model(str(destination), num_iteration=booster.best_iteration)
            continuation[task] = dynamics
        else:
            shutil.copy2(source, destination)
            booster = lgb.Booster(model_file=str(destination))
            continuation[task] = {
                "continued": False,
                "base_iteration": booster.current_iteration(),
                "best_iteration_total": booster.current_iteration(),
            }
        models[task] = booster
        continuation[task]["model"] = destination.name
        continuation[task]["model_sha256"] = sha256_file(destination)
        (args.output_dir / "continuation_dynamics_partial.json").write_text(
            json.dumps(continuation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    regression, probabilities = symmetric_predictions(
        lambda x: models["regression"].predict(x, num_iteration=models["regression"].best_iteration),
        lambda x: models["classification"].predict(x, num_iteration=models["classification"].best_iteration),
        arrays["validation"]["features"],
        manifest["feature_specification"],
        batch_rows=args.prediction_batch_rows,
    )
    metrics = evaluate_predictions(
        arrays["validation"]["delta"], arrays["validation"]["class"], regression, probabilities
    )
    np.savez_compressed(
        args.output_dir / "validation_predictions.npz",
        regression=regression,
        probabilities=probabilities.astype(np.float16),
    )
    result = {
        "schema_version": "1.0.0",
        "architecture": "lightgbm_full_train_continued_until_early_stop_observable",
        "library_version": lgb.__version__,
        "base_result": str(base_result_path.resolve()),
        "base_result_sha256": sha256_file(base_result_path),
        "continuation_contract": vars(args)
        | {
            "feature_cache": str(args.feature_cache),
            "base_dir": str(args.base_dir),
            "output_dir": str(args.output_dir),
        },
        "continuation_dynamics": continuation,
        "validation_metrics": metrics,
        "directional_symmetrization": "reg=0.5*(forward-reverse); prob=0.5*(forward+swap(reverse))",
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metrics": metrics, "continuation": continuation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
