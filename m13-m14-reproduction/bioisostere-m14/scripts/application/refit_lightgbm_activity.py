#!/usr/bin/env python3
"""延长 LightGBM 入围配置并扩大样本复训，避免轮数上限造成假收敛。"""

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

from scripts.application.train_lightgbm_activity import fit_one, sampled_data  # noqa: E402
from bioisostere_pipeline.modeling.tabular_features import sha256_file  # noqa: E402
from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    evaluate_predictions,
    load_tabular_cache,
    stratified_sample_indices,
    symmetric_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 入围超参的扩大样本延长训练")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-top", type=int, default=2)
    parser.add_argument("--selection-rows", type=int, default=4_000_000)
    parser.add_argument("--selection-validation-rows", type=int, default=500_000)
    parser.add_argument("--final-rows", type=int, default=0, help="0 表示全部训练集")
    parser.add_argument("--num-boost-round", type=int, default=3_500)
    parser.add_argument("--early-stopping-rounds", type=int, default=200)
    parser.add_argument("--prediction-batch-rows", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args()


def read_candidates(source: Path, task: str, top: int) -> list[dict[str, Any]]:
    records = json.loads((source / f"{task}_promotion.json").read_text(encoding="utf-8"))
    records.sort(key=lambda item: item["score"], reverse=True)
    return records[: max(1, top)]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    selection_indices = stratified_sample_indices(
        arrays["train"]["class"], args.selection_rows, seed=args.seed
    )
    selection_validation_indices = stratified_sample_indices(
        arrays["validation"]["class"], args.selection_validation_rows, seed=args.seed + 1
    )
    selection_train = sampled_data(arrays["train"], selection_indices)
    selection_validation = sampled_data(arrays["validation"], selection_validation_indices)

    chosen_parameters: dict[str, dict[str, Any]] = {}
    selection_dynamics: dict[str, list[dict[str, Any]]] = {}
    for task in ("regression", "classification"):
        task_records = []
        for rank, candidate in enumerate(read_candidates(args.source_dir, task, args.candidate_top), 1):
            booster, dynamics = fit_one(
                task,
                candidate["parameters"],
                selection_train,
                selection_validation,
                rounds=args.num_boost_round,
                stopping_rounds=args.early_stopping_rounds,
            )
            model_path = args.output_dir / f"{task}_selection_{rank}.txt"
            booster.save_model(str(model_path), num_iteration=booster.best_iteration)
            task_records.append(
                {
                    "source_promotion_rank": rank,
                    "source_trial": candidate.get("source_trial"),
                    "parameters": candidate["parameters"],
                    **dynamics,
                    "model": model_path.name,
                    "model_sha256": sha256_file(model_path),
                }
            )
            (args.output_dir / "selection_dynamics.json").write_text(
                json.dumps(selection_dynamics | {task: task_records}, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
        task_records.sort(key=lambda item: item["score"], reverse=True)
        selection_dynamics[task] = task_records
        chosen_parameters[task] = task_records[0]["parameters"]

    full_train_rows = len(arrays["train"]["class"])
    final_rows = full_train_rows if args.final_rows <= 0 else min(args.final_rows, full_train_rows)
    if final_rows == full_train_rows:
        # 保留 feature memmap，避免在 LightGBM 构建 Dataset 前额外复制约 28 GiB。
        final_train = (
            arrays["train"]["features"],
            np.asarray(arrays["train"]["delta"], dtype=np.float32),
            np.asarray(arrays["train"]["class"], dtype=np.int8),
        )
    else:
        final_indices = stratified_sample_indices(
            arrays["train"]["class"], final_rows, seed=args.seed + 2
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
            chosen_parameters[task],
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
            "hit_round_limit": int(booster.best_iteration) >= args.num_boost_round - 5,
        }

    specification = manifest["feature_specification"]
    regression_prediction, probabilities = symmetric_predictions(
        lambda x: models["regression"].predict(x, num_iteration=models["regression"].best_iteration),
        lambda x: models["classification"].predict(x, num_iteration=models["classification"].best_iteration),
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
        "architecture": "lightgbm_direction_symmetrized_dual_head_extended_refit",
        "library_version": lgb.__version__,
        "feature_cache": str(args.feature_cache.resolve()),
        "source_search": str(args.source_dir.resolve()),
        "source_result_sha256": sha256_file(args.source_dir / "result.json"),
        "search_contract": vars(args)
        | {
            "feature_cache": str(args.feature_cache),
            "source_dir": str(args.source_dir),
            "output_dir": str(args.output_dir),
        },
        "selection_train_rows": len(selection_indices),
        "selection_validation_rows": len(selection_validation_indices),
        "selection_dynamics": selection_dynamics,
        "chosen_parameters": chosen_parameters,
        "final_train_rows": final_rows,
        "final_dynamics": final_dynamics,
        "validation_metrics": metrics,
        "directional_symmetrization": "reg=0.5*(forward-reverse); prob=0.5*(forward+swap(reverse))",
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metrics": metrics, "dynamics": final_dynamics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
