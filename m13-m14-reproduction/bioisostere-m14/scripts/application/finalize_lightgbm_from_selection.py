#!/usr/bin/env python3
"""从已完成的入围复赛选择超参，用全量 train 做不同轮数上限的最终训练。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.application.train_lightgbm_activity import fit_one  # noqa: E402
from bioisostere_pipeline.modeling.tabular_features import sha256_file  # noqa: E402
from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    evaluate_predictions,
    load_tabular_cache,
    symmetric_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 入围配置全量延长训练")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--selection-dynamics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--regression-rounds", type=int, default=4_000)
    parser.add_argument("--classification-rounds", type=int, default=6_000)
    parser.add_argument("--early-stopping-rounds", type=int, default=300)
    parser.add_argument("--prediction-batch-rows", type=int, default=65_536)
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    selection = json.loads(args.selection_dynamics.read_text(encoding="utf-8"))
    chosen = {
        task: max(selection[task], key=lambda item: item["score"])
        for task in ("regression", "classification")
    }
    full_train = (
        arrays["train"]["features"],
        np.asarray(arrays["train"]["delta"], dtype=np.float32),
        np.asarray(arrays["train"]["class"], dtype=np.int8),
    )
    full_validation = (
        arrays["validation"]["features"],
        np.asarray(arrays["validation"]["delta"], dtype=np.float32),
        np.asarray(arrays["validation"]["class"], dtype=np.int8),
    )
    round_caps = {
        "regression": args.regression_rounds,
        "classification": args.classification_rounds,
    }
    models: dict[str, lgb.Booster] = {}
    dynamics: dict[str, Any] = {}
    for task in ("regression", "classification"):
        booster, record = fit_one(
            task,
            chosen[task]["parameters"],
            full_train,
            full_validation,
            rounds=round_caps[task],
            stopping_rounds=args.early_stopping_rounds,
        )
        model_path = args.output_dir / f"lightgbm_{task}.txt"
        booster.save_model(str(model_path), num_iteration=booster.best_iteration)
        models[task] = booster
        fraction = float(booster.best_iteration / round_caps[task])
        dynamics[task] = {
            **record,
            "round_cap": round_caps[task],
            "best_iteration_fraction": fraction,
            "near_round_cap": fraction >= 0.95,
            "model": model_path.name,
            "model_sha256": sha256_file(model_path),
        }
        (args.output_dir / "training_dynamics_partial.json").write_text(
            json.dumps(dynamics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    specification = manifest["feature_specification"]
    regression, probabilities = symmetric_predictions(
        lambda x: models["regression"].predict(x, num_iteration=models["regression"].best_iteration),
        lambda x: models["classification"].predict(x, num_iteration=models["classification"].best_iteration),
        arrays["validation"]["features"],
        specification,
        batch_rows=args.prediction_batch_rows,
    )
    metrics = evaluate_predictions(
        arrays["validation"]["delta"],
        arrays["validation"]["class"],
        regression,
        probabilities,
    )
    np.savez_compressed(
        args.output_dir / "validation_predictions.npz",
        regression=regression,
        probabilities=probabilities.astype(np.float16),
    )
    result = {
        "schema_version": "1.0.0",
        "architecture": "lightgbm_direction_symmetrized_dual_head_full_train_extended",
        "library_version": lgb.__version__,
        "feature_cache": str(args.feature_cache.resolve()),
        "feature_cache_manifest_sha256": sha256_file(args.feature_cache / "manifest.json"),
        "selection_dynamics": str(args.selection_dynamics.resolve()),
        "selection_dynamics_sha256": sha256_file(args.selection_dynamics),
        "training_contract": vars(args)
        | {
            "feature_cache": str(args.feature_cache),
            "selection_dynamics": str(args.selection_dynamics),
            "output_dir": str(args.output_dir),
        },
        "chosen_selection_records": chosen,
        "final_train_rows": len(arrays["train"]["class"]),
        "final_validation_rows": len(arrays["validation"]["class"]),
        "final_dynamics": dynamics,
        "validation_metrics": metrics,
        "directional_symmetrization": "reg=0.5*(forward-reverse); prob=0.5*(forward+swap(reverse))",
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metrics": metrics, "dynamics": dynamics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
