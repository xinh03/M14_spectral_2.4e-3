#!/usr/bin/env python3
"""LightGBM 蛋白条件置换与语义块重要性分析，只使用 validation。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    evaluate_predictions,
    load_tabular_cache,
    stratified_sample_indices,
    symmetric_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 模态贡献分析")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-rows", type=int, default=250_000)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args()


def block_importance(model: lgb.Booster, slices: dict[str, list[int]]) -> dict[str, float]:
    gain = model.feature_importance(importance_type="gain").astype(np.float64)
    total = max(float(gain.sum()), np.finfo(float).eps)
    return {
        name: float(gain[int(start) : int(stop)].sum() / total)
        for name, (start, stop) in slices.items()
    }


def permute_protein_condition(
    features: np.ndarray,
    slices: dict[str, list[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    result = np.asarray(features, dtype=np.float32).copy()
    permutation = rng.permutation(len(result))
    for name in ("protein_esm", "protein_kmer", "protein_composition", "protein_log_length"):
        target = slice(*slices[name])
        result[:, target] = result[permutation, target]
    molecule_delta = result[:, slice(*slices["molecule_delta"])]
    fragment_delta = result[:, slice(*slices["fragment_delta"])]
    esm = result[:, slice(*slices["protein_esm"])]
    result[:, slice(*slices["molecule_protein_interaction"])] = (
        molecule_delta * esm[:, : molecule_delta.shape[1]]
    )
    result[:, slice(*slices["fragment_protein_interaction"])] = (
        fragment_delta * esm[:, : fragment_delta.shape[1]]
    )
    return result


def main() -> None:
    args = parse_args()
    manifest, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    result = json.loads((args.model_dir / "result.json").read_text(encoding="utf-8"))
    models = {
        task: lgb.Booster(model_file=str(args.model_dir / result["final_dynamics"][task]["model"]))
        for task in ("regression", "classification")
    }
    indices = stratified_sample_indices(
        arrays["validation"]["class"], args.validation_rows, seed=args.seed
    )
    features = np.asarray(arrays["validation"]["features"][indices], dtype=np.float32)
    truth_regression = np.asarray(arrays["validation"]["delta"][indices])
    truth_class = np.asarray(arrays["validation"]["class"][indices])
    specification = manifest["feature_specification"]

    def predict(values: np.ndarray) -> dict:
        regression, probabilities = symmetric_predictions(
            models["regression"].predict,
            models["classification"].predict,
            values,
            specification,
        )
        return evaluate_predictions(
            truth_regression, truth_class, regression, probabilities
        )

    baseline = predict(features)
    permutation_runs = []
    for repeat in range(5):
        shuffled = permute_protein_condition(
            features, specification["slices"], np.random.default_rng(args.seed + repeat + 1)
        )
        permutation_runs.append(predict(shuffled))
    payload = {
        "schema_version": "1.0.0",
        "validation_rows": int(len(indices)),
        "baseline": baseline,
        "protein_condition_permutation_runs": permutation_runs,
        "protein_permutation_mean": {
            "r2": float(np.mean([item["regression"]["r2"] for item in permutation_runs])),
            "macro_f1": float(
                np.mean([item["classification"]["macro_f1"] for item in permutation_runs])
            ),
            "mcc": float(np.mean([item["classification"]["mcc"] for item in permutation_runs])),
            "composite": float(np.mean([item["validation_composite"] for item in permutation_runs])),
        },
        "grouped_gain_importance": {
            task: block_importance(model, specification["slices"])
            for task, model in models.items()
        },
        "interpretation_contract": (
            "蛋白条件置换把同一行的 ESM/k-mer/组成/长度共同换成另一条 validation 蛋白，"
            "并从置换后的 ESM 重算两类蛋白交互项；它衡量模型对蛋白条件的依赖，"
            "不是因果消融，也不等同于只用分子重新训练。"
        ),
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["protein_permutation_mean"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
