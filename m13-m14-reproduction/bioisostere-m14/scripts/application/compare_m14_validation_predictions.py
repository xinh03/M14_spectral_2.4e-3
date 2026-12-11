#!/usr/bin/env python3
"""Paired B0/B1 analysis on the frozen development-validation partition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from evaluate_m13_multiscenario import infer, probabilistic_metrics_for_mask
from evaluate_m7_four_class import json_finite
from train_m8_bidirectional_fragment import M12Dataset
from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    M13ProbabilisticEndpointDelta,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.endpoint_tasks import ENDPOINT_NAMES
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


def load_model(path: Path) -> tuple[M13ProbabilisticEndpointDelta, dict[str, Any]]:
    checkpoint = torch.load(path.resolve(), map_location="cpu", weights_only=False)
    config = dict(checkpoint["config"])
    if config.get("model_version") != "m13":
        raise ValueError(f"checkpoint is not M13: {path}")
    model = M13ProbabilisticEndpointDelta(
        dimension=384,
        heads=8,
        interaction_layers=int(config["interaction_layers"]),
        protein_latent_count=int(config["protein_latents"]),
        protein_layers=2,
        fragment_cross_layers=int(config["fragment_cross_layers"]),
        shell_hops=int(config.get("shell_hops", 2)),
        endpoint_dim=16,
        dropout=float(config["dropout"]),
        sigma_floor=float(config.get("sigma_floor", 0.05)),
        initial_sigma=float(config.get("initial_sigma", 0.40)),
        scale_mode=str(config.get("scale_mode", "heteroscedastic")),
        detach_scale_features=bool(config.get("detach_scale_features", False)),
        kd_residual_adapter_dim=int(config.get("kd_residual_adapter_dim", 0)),
    ).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, config


def paired_summary(
    truth: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    selected: np.ndarray,
) -> dict[str, float | int]:
    index = np.flatnonzero(selected)
    observed = truth[index]
    error_a = np.abs(prediction_a[index] - observed)
    error_b = np.abs(prediction_b[index] - observed)
    difference = error_b - error_a
    denominator = np.sum((observed - observed.mean()) ** 2)
    r2_a = 1.0 - np.sum((prediction_a[index] - observed) ** 2) / denominator
    r2_b = 1.0 - np.sum((prediction_b[index] - observed) ** 2) / denominator
    return {
        "rows": len(index),
        "mae_a": float(error_a.mean()),
        "mae_b": float(error_b.mean()),
        "delta_mae_b_minus_a": float(difference.mean()),
        "median_delta_absolute_error": float(np.median(difference)),
        "fraction_b_lower_absolute_error": float(np.mean(error_b < error_a)),
        "r2_a": float(r2_a),
        "r2_b": float(r2_b),
        "delta_r2_b_minus_a": float(r2_b - r2_a),
    }


def paired_bootstrap(
    truth: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    delta_mae = np.empty(resamples, dtype=np.float64)
    delta_r2 = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        chosen = rng.integers(0, len(truth), len(truth))
        observed = truth[chosen]
        a = prediction_a[chosen]
        b = prediction_b[chosen]
        delta_mae[index] = np.abs(b - observed).mean() - np.abs(a - observed).mean()
        denominator = np.sum((observed - observed.mean()) ** 2)
        r2_a = 1.0 - np.sum((a - observed) ** 2) / denominator
        r2_b = 1.0 - np.sum((b - observed) ** 2) / denominator
        delta_r2[index] = r2_b - r2_a
    return {
        "delta_mae_b_minus_a_95ci": np.quantile(delta_mae, [0.025, 0.975]).tolist(),
        "delta_r2_b_minus_a_95ci": np.quantile(delta_r2, [0.025, 0.975]).tolist(),
    }


def risk_at_coverage(
    truth: np.ndarray, prediction: np.ndarray, sigma: np.ndarray
) -> dict[str, float]:
    order = np.argsort(sigma, kind="stable")
    result = {}
    for coverage in (0.25, 0.50, 0.75, 1.0):
        count = max(1, int(round(len(order) * coverage)))
        selected = order[:count]
        result[f"mae_at_{coverage:.2f}_coverage"] = float(
            np.abs(prediction[selected] - truth[selected]).mean()
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-a", type=Path, required=True)
    parser.add_argument("--checkpoint-b", type=Path, required=True)
    parser.add_argument("--name-a", default="b0_m13_fast_epoch80")
    parser.add_argument("--name-b", default="b1_endpoint_constant_epoch80")
    parser.add_argument(
        "--allow-training-batch-size-difference",
        action="store_true",
        help="allow a deliberate training batch-size ablation while keeping inference paired",
    )
    parser.add_argument(
        "--allow-training-seed-difference",
        action="store_true",
        help="allow a deliberate training-seed replicate while keeping inference paired",
    )
    parser.add_argument("--allow-protein-mode-difference", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--topology-cache", type=Path, required=True)
    parser.add_argument("--protein-residue-cache", type=Path)
    parser.add_argument("--protein-pocket-map", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-resamples", type=int, default=500)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("paired validation inference requires CUDA")

    manifest = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    validation_artifact = manifest["artifacts"]["validation"]
    validation_path = Path(validation_artifact["path"]).resolve()
    if sha256_file(validation_path) != validation_artifact["sha256"]:
        raise RuntimeError("validation SHA-256 does not match manifest")

    model_a, config_a = load_model(args.checkpoint_a)
    model_b, config_b = load_model(args.checkpoint_b)
    training_config_differences = {}
    for key in (
        "train", "validation", "seed", "batch_size", "lr", "dropout",
        "interaction_layers", "fragment_cross_layers", "protein_latents", "protein_mode",
    ):
        if config_a.get(key) != config_b.get(key):
            if key == "batch_size" and args.allow_training_batch_size_difference:
                training_config_differences[key] = {
                    "a": config_a.get(key),
                    "b": config_b.get(key),
                    "allowed": True,
                }
                continue
            if key == "seed" and args.allow_training_seed_difference:
                training_config_differences[key] = {
                    "a": config_a.get(key),
                    "b": config_b.get(key),
                    "allowed": True,
                }
                continue
            if key == "protein_mode" and args.allow_protein_mode_difference:
                training_config_differences[key] = {
                    "a": config_a.get(key),
                    "b": config_b.get(key),
                    "allowed": True,
                }
                continue
            raise RuntimeError(f"paired checkpoints differ on {key}")

    def dataset_for(config: dict[str, Any]) -> M12Dataset:
        mode = str(config.get("protein_mode", "pooled"))
        if mode in {"residue", "pocket"} and args.protein_residue_cache is None:
            raise ValueError(f"protein mode {mode} requires --protein-residue-cache")
        if mode == "pocket" and args.protein_pocket_map is None:
            raise ValueError("protein mode pocket requires --protein-pocket-map")
        return M12Dataset(
            validation_path,
            args.esm_cache.resolve(),
            args.graph_cache.resolve(),
            args.topology_cache.resolve(),
            protein_mode=mode,
            protein_residue_cache_path=(
                args.protein_residue_cache.resolve()
                if args.protein_residue_cache is not None
                else None
            ),
            protein_pocket_map_path=(
                args.protein_pocket_map.resolve()
                if args.protein_pocket_map is not None
                else None
            ),
        )

    dataset_a = dataset_for(config_a)
    dataset_b = dataset_for(config_b)
    arrays_a = infer(
        model_a, dataset_a, batch_size=args.batch_size, workers=args.workers,
        device=torch.device("cuda:0"),
    )
    del model_a
    torch.cuda.empty_cache()
    arrays_b = infer(
        model_b, dataset_b, batch_size=args.batch_size, workers=args.workers,
        device=torch.device("cuda:0"),
    )

    truth = np.asarray(arrays_a["truth"], dtype=np.float64)
    if not np.array_equal(truth, np.asarray(arrays_b["truth"], dtype=np.float64)):
        raise RuntimeError("paired inference truth rows differ")
    endpoint = np.asarray(arrays_a["endpoint"], dtype=np.int64)
    prediction_a = np.asarray(arrays_a["prediction"], dtype=np.float64)
    prediction_b = np.asarray(arrays_b["prediction"], dtype=np.float64)
    sigma_a = np.exp(0.5 * np.asarray(arrays_a["log_variance"], dtype=np.float64))
    sigma_b = np.exp(0.5 * np.asarray(arrays_b["log_variance"], dtype=np.float64))
    metadata = pq.read_table(
        validation_path, columns=["evidence_id", "quality_tier", "sequence_sha256"]
    ).to_pydict()
    evidence_ids = np.asarray(metadata["evidence_id"], dtype=str)
    tier = np.asarray(metadata["quality_tier"], dtype=str)
    pocket_sequences = set()
    if args.protein_pocket_map is not None:
        pocket_rows = pq.read_table(
            args.protein_pocket_map.resolve(),
            columns=["sequence_sha256", "pocket_available"],
        ).to_pylist()
        pocket_sequences = {
            str(row["sequence_sha256"])
            for row in pocket_rows
            if row["pocket_available"]
        }
    pocket_available = np.asarray(
        [str(value) in pocket_sequences for value in metadata["sequence_sha256"]],
        dtype=bool,
    )
    masks = {
        "all": np.ones(len(dataset), dtype=bool),
        "ki": endpoint == 0,
        "kd": endpoint == 1,
        "tier1": tier == "Tier1_internal",
        "tier2": tier == "Tier2_local_not_Tier1",
        "abs_delta_le_0p3": np.abs(truth) <= 0.3,
        "abs_delta_0p3_to_1": (np.abs(truth) > 0.3) & (np.abs(truth) <= 1.0),
        "abs_delta_gt_1": np.abs(truth) > 1.0,
    }
    if pocket_sequences:
        masks["pocket_available"] = pocket_available
        masks["pocket_fallback"] = ~pocket_available
    comparisons = {
        name: paired_summary(truth, prediction_a, prediction_b, mask)
        for name, mask in masks.items()
    }
    comparisons["all"].update(
        paired_bootstrap(
            truth, prediction_a, prediction_b,
            resamples=args.bootstrap_resamples, seed=20260819,
        )
    )
    absolute_error_a = np.abs(prediction_a - truth)
    absolute_error_b = np.abs(prediction_b - truth)
    report = json_finite(
        {
            "schema_version": "1.0.0",
            "created_utc": utc_now(),
            "status": "completed_paired_development_validation_analysis",
            "training_config_differences": training_config_differences,
            "a": {
                "name": args.name_a,
                "checkpoint": str(args.checkpoint_a.resolve()),
                "sha256": sha256_file(args.checkpoint_a),
                "metrics": probabilistic_metrics_for_mask(arrays_a, masks["all"]),
                "sigma_absolute_error_pearson": float(
                    np.corrcoef(sigma_a, absolute_error_a)[0, 1]
                ),
                "risk_at_coverage": risk_at_coverage(truth, prediction_a, sigma_a),
            },
            "b": {
                "name": args.name_b,
                "checkpoint": str(args.checkpoint_b.resolve()),
                "sha256": sha256_file(args.checkpoint_b),
                "metrics": probabilistic_metrics_for_mask(arrays_b, masks["all"]),
                "sigma_absolute_error_pearson": float(
                    np.corrcoef(sigma_b, absolute_error_b)[0, 1]
                ),
                "risk_at_coverage": risk_at_coverage(truth, prediction_b, sigma_b),
            },
            "paired": comparisons,
            "validation": {
                "path": str(validation_path),
                "rows": len(dataset_a),
                "sha256": validation_artifact["sha256"],
                "protein_pocket_map_sha256": (
                    sha256_file(args.protein_pocket_map)
                    if args.protein_pocket_map is not None
                    else None
                ),
            },
        }
    )
    args.output.mkdir(parents=True)
    predictions = pa.table(
        {
            "evidence_id": evidence_ids,
            "endpoint": [ENDPOINT_NAMES[index] for index in endpoint],
            "true_delta_pactivity": truth,
            "b0_prediction": prediction_a,
            "b1_prediction": prediction_b,
            "b0_sigma": sigma_a,
            "b1_sigma": sigma_b,
            "b0_absolute_error": absolute_error_a,
            "b1_absolute_error": absolute_error_b,
            "b1_minus_b0_absolute_error": absolute_error_b - absolute_error_a,
            "quality_tier": tier,
        }
    )
    prediction_path = args.output / "validation_predictions.parquet"
    pq.write_table(predictions, prediction_path, compression="zstd")
    report["predictions"] = {
        "path": str(prediction_path), "sha256": sha256_file(prediction_path)
    }
    atomic_write_json(args.output / "paired_analysis.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
