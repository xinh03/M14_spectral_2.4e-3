#!/usr/bin/env python3
"""Evaluate M15 development checkpoints on a label-blind manual target panel."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from compare_m14_validation_predictions import load_model
from evaluate_m13_multiscenario import infer
from train_m8_bidirectional_fragment import M12Dataset
from bioisostere_pipeline.modeling.data import sha256_file


def regression(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - truth
    denominator = np.square(truth - truth.mean()).sum()
    return {
        "rows": len(truth),
        "r2": float(1.0 - np.square(residual).sum() / denominator),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
        "spearman": float(spearmanr(truth, prediction).statistic),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--topology-cache", type=Path, required=True)
    parser.add_argument("--protein-residue-cache", type=Path, required=True)
    parser.add_argument("--protein-pocket-map", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--name", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if len(args.checkpoint) != len(args.name):
        raise ValueError("--checkpoint and --name counts differ")
    if not torch.cuda.is_available():
        raise RuntimeError("manual panel evaluation requires CUDA")

    panel = json.loads(args.panel_manifest.read_text(encoding="utf-8"))
    selected = panel["suggested_targets"]
    selected_ids = {str(row["target_chembl_id"]) for row in selected}
    panel_metadata = {str(row["target_chembl_id"]): row for row in selected}
    metadata = pq.read_table(
        args.validation,
        columns=["target_chembl_id", "standard_type", "evidence_id"],
    ).to_pydict()
    targets = np.asarray(metadata["target_chembl_id"], dtype=str)
    endpoints = np.asarray(metadata["standard_type"], dtype=str)
    panel_mask = np.asarray([value in selected_ids for value in targets], dtype=bool)

    model_results = {}
    predictions = {}
    common_truth = None
    for name, checkpoint_path in zip(args.name, args.checkpoint):
        model, config = load_model(checkpoint_path)
        mode = str(config.get("protein_mode", "pooled"))
        dataset = M12Dataset(
            args.validation,
            args.esm_cache,
            args.graph_cache,
            args.topology_cache,
            protein_mode=mode,
            protein_residue_cache_path=(
                args.protein_residue_cache if mode in {"residue", "pocket"} else None
            ),
            protein_pocket_map_path=(
                args.protein_pocket_map if mode == "pocket" else None
            ),
        )
        arrays = infer(
            model,
            dataset,
            batch_size=args.batch_size,
            workers=args.workers,
            device=torch.device("cuda:0"),
        )
        del model, dataset
        torch.cuda.empty_cache()
        truth = np.asarray(arrays["truth"], dtype=np.float64)
        prediction = np.asarray(arrays["prediction"], dtype=np.float64)
        if common_truth is None:
            common_truth = truth
        elif not np.array_equal(common_truth, truth):
            raise RuntimeError("checkpoint inference truth order differs")
        per_target = {}
        for target in sorted(selected_ids):
            mask = targets == target
            row = {"all": regression(truth[mask], prediction[mask])}
            for endpoint in ("KI", "KD"):
                endpoint_mask = mask & (endpoints == endpoint)
                if endpoint_mask.sum() >= 2:
                    row[endpoint] = regression(
                        truth[endpoint_mask], prediction[endpoint_mask]
                    )
            per_target[target] = {**panel_metadata[target], **row}
        target_r2 = np.asarray(
            [row["all"]["r2"] for row in per_target.values()], dtype=np.float64
        )
        target_mae = np.asarray(
            [row["all"]["mae"] for row in per_target.values()], dtype=np.float64
        )
        model_results[name] = {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "protein_mode": mode,
            "pooled_panel": regression(truth[panel_mask], prediction[panel_mask]),
            "target_macro": {
                "targets": len(per_target),
                "mean_r2": float(target_r2.mean()),
                "median_r2": float(np.median(target_r2)),
                "positive_r2_targets": int(np.sum(target_r2 > 0)),
                "mean_mae": float(target_mae.mean()),
                "median_mae": float(np.median(target_mae)),
            },
            "per_target": per_target,
        }
        predictions[name] = prediction

    reference_name = args.name[0]
    reference = predictions[reference_name]
    comparisons = {}
    for name in args.name[1:]:
        candidate = predictions[name]
        per_target = {}
        wins = 0
        for target in sorted(selected_ids):
            mask = targets == target
            baseline_metrics = regression(common_truth[mask], reference[mask])
            candidate_metrics = regression(common_truth[mask], candidate[mask])
            delta = {
                "delta_r2": candidate_metrics["r2"] - baseline_metrics["r2"],
                "delta_mae": candidate_metrics["mae"] - baseline_metrics["mae"],
            }
            wins += int(delta["delta_mae"] < 0)
            per_target[target] = delta
        comparisons[f"{name}_minus_{reference_name}"] = {
            "mae_win_targets": wins,
            "per_target": per_target,
        }

    report = {
        "schema_version": "m15-manual-target-panel-evaluation-v1",
        "development_only": True,
        "panel_manifest": str(args.panel_manifest.resolve()),
        "panel_manifest_sha256": sha256_file(args.panel_manifest),
        "validation_sha256": sha256_file(args.validation),
        "panel_rows": int(panel_mask.sum()),
        "panel_targets": len(selected_ids),
        "reference_model": reference_name,
        "models": model_results,
        "comparisons": comparisons,
    }
    args.output.mkdir(parents=True)
    (args.output / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
