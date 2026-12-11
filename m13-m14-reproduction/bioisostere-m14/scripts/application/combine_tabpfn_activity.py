#!/usr/bin/env python3
"""把独立搜索的 TabPFN 回归/分类头在同一 validation 子集上合并评价。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bioisostere_pipeline.modeling.tabular_features import sha256_file  # noqa: E402
from bioisostere_pipeline.modeling.tabular_training import (  # noqa: E402
    evaluate_predictions,
    load_tabular_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 TabPFN 双任务 validation 结果")
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--regression-dir", type=Path, required=True)
    parser.add_argument("--classification-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-hash-verification", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _, arrays = load_tabular_cache(
        args.feature_cache, verify_hashes=not args.skip_hash_verification
    )
    regression_indices = np.load(args.regression_dir / "final_validation_indices.npy")
    classification_indices = np.load(args.classification_dir / "final_validation_indices.npy")
    if not np.array_equal(regression_indices, classification_indices):
        raise RuntimeError("回归和分类结果不是同一个 validation 子集，禁止拼接")
    regression = np.load(args.regression_dir / "ensemble_validation_prediction.npy")
    probabilities = np.load(args.classification_dir / "ensemble_validation_prediction.npy")
    metrics = evaluate_predictions(
        np.asarray(arrays["validation"]["delta"][regression_indices]),
        np.asarray(arrays["validation"]["class"][regression_indices]),
        regression,
        probabilities,
    )
    result = {
        "schema_version": "1.0.0",
        "architecture": "tabpfn_v2_direction_symmetrized_dual_head_seed_ensemble",
        "regression_result": str((args.regression_dir / "result.json").resolve()),
        "regression_result_sha256": sha256_file(args.regression_dir / "result.json"),
        "classification_result": str((args.classification_dir / "result.json").resolve()),
        "classification_result_sha256": sha256_file(args.classification_dir / "result.json"),
        "validation_rows": int(len(regression_indices)),
        "validation_metrics": metrics,
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    np.save(args.output_dir / "validation_indices.npy", regression_indices)
    (args.output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
