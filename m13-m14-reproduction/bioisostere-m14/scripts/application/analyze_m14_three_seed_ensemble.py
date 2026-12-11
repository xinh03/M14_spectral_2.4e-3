#!/usr/bin/env python3
"""Evaluate an unfitted equal-weight B5 three-seed validation ensemble."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - truth
    denominator = np.sum((truth - truth.mean()) ** 2)
    return {
        "rows": len(truth),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denominator),
    }


def mixture_nll(
    truth: np.ndarray, predictions: np.ndarray, sigmas: np.ndarray
) -> float:
    log_density = -0.5 * (
        math.log(2.0 * math.pi)
        + 2.0 * np.log(sigmas)
        + ((truth - predictions) / sigmas) ** 2
    )
    maximum = log_density.max(axis=0)
    log_mixture = maximum + np.log(
        np.exp(log_density - maximum).mean(axis=0)
    )
    return float(-log_mixture.mean())


def paired_bootstrap(
    truth: np.ndarray,
    reference: np.ndarray,
    ensemble: np.ndarray,
    *,
    resamples: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(20260820)
    delta_mae = np.empty(resamples)
    delta_r2 = np.empty(resamples)
    for index in range(resamples):
        chosen = rng.integers(0, len(truth), len(truth))
        observed = truth[chosen]
        first = reference[chosen]
        second = ensemble[chosen]
        delta_mae[index] = np.abs(second - observed).mean() - np.abs(first - observed).mean()
        denominator = np.sum((observed - observed.mean()) ** 2)
        delta_r2[index] = (
            np.sum((first - observed) ** 2)
            - np.sum((second - observed) ** 2)
        ) / denominator
    return {
        "delta_mae_ensemble_minus_seed03_95ci": np.quantile(
            delta_mae, [0.025, 0.975]
        ).tolist(),
        "delta_r2_ensemble_minus_seed03_95ci": np.quantile(
            delta_r2, [0.025, 0.975]
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed03-seed04", type=Path, required=True)
    parser.add_argument("--seed03-seed05", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    first = pq.read_table(args.seed03_seed04).to_pydict()
    second = pq.read_table(args.seed03_seed05).to_pydict()
    evidence_id = np.asarray(first["evidence_id"], dtype=str)
    truth = np.asarray(first["true_delta_pactivity"], dtype=np.float64)
    endpoint = np.asarray(first["endpoint"], dtype=str)
    if not np.array_equal(evidence_id, np.asarray(second["evidence_id"], dtype=str)):
        raise RuntimeError("seed prediction evidence_id order differs")
    if not np.array_equal(truth, np.asarray(second["true_delta_pactivity"], dtype=np.float64)):
        raise RuntimeError("seed prediction truth differs")
    repeated_seed03 = np.abs(
        np.asarray(first["b0_prediction"], dtype=np.float64)
        - np.asarray(second["b0_prediction"], dtype=np.float64)
    )
    if repeated_seed03.max() > 2e-5:
        raise RuntimeError(f"repeated seed03 inference exceeds tolerance: {repeated_seed03.max()}")

    predictions = np.stack(
        [
            np.asarray(first["b0_prediction"], dtype=np.float64),
            np.asarray(first["b1_prediction"], dtype=np.float64),
            np.asarray(second["b1_prediction"], dtype=np.float64),
        ]
    )
    sigmas = np.stack(
        [
            np.asarray(first["b0_sigma"], dtype=np.float64),
            np.asarray(first["b1_sigma"], dtype=np.float64),
            np.asarray(second["b1_sigma"], dtype=np.float64),
        ]
    )
    ensemble = predictions.mean(axis=0)
    epistemic_sd = predictions.std(axis=0)
    total_sd = np.sqrt(np.mean(sigmas**2, axis=0) + np.var(predictions, axis=0))
    seed_names = ("20260803", "20260804", "20260805")
    seed_metrics = {
        name: metrics(truth, prediction)
        for name, prediction in zip(seed_names, predictions)
    }
    masks = {
        "all": np.ones(len(truth), dtype=bool),
        "Ki": endpoint == "Ki",
        "Kd": endpoint == "Kd",
    }
    report = {
        "schema_version": "1.0.0",
        "status": "completed_equal_weight_three_seed_development_validation_ensemble",
        "method": "unfitted_equal_weight_mean_of_epoch80_predictions",
        "seeds": list(seed_names),
        "seed_metrics": seed_metrics,
        "seed_r2_mean": float(np.mean([row["r2"] for row in seed_metrics.values()])),
        "seed_r2_sample_sd": float(np.std([row["r2"] for row in seed_metrics.values()], ddof=1)),
        "ensemble": {
            name: metrics(truth[mask], ensemble[mask])
            for name, mask in masks.items()
        },
        "mixture_gaussian_nll": mixture_nll(truth, predictions, sigmas),
        "uncertainty": {
            "mean_epistemic_sd": float(epistemic_sd.mean()),
            "mean_total_sd": float(total_sd.mean()),
            "total_sd_absolute_error_pearson": float(
                np.corrcoef(total_sd, np.abs(ensemble - truth))[0, 1]
            ),
        },
        "repeated_seed03_inference_audit": {
            "max_absolute_difference": float(repeated_seed03.max()),
            "mean_absolute_difference": float(repeated_seed03.mean()),
            "acceptance_tolerance": 2e-5,
        },
    }
    report["ensemble_vs_seed03"] = {
        "delta_mae": report["ensemble"]["all"]["mae"] - seed_metrics["20260803"]["mae"],
        "delta_r2": report["ensemble"]["all"]["r2"] - seed_metrics["20260803"]["r2"],
        **paired_bootstrap(
            truth,
            predictions[0],
            ensemble,
            resamples=args.bootstrap_resamples,
        ),
    }
    args.output.mkdir(parents=True)
    prediction_path = args.output / "validation_predictions.parquet"
    pq.write_table(
        pa.table(
            {
                "evidence_id": evidence_id,
                "endpoint": endpoint,
                "true_delta_pactivity": truth,
                "seed20260803_prediction": predictions[0],
                "seed20260804_prediction": predictions[1],
                "seed20260805_prediction": predictions[2],
                "ensemble_prediction": ensemble,
                "epistemic_sd": epistemic_sd,
                "ensemble_total_sd": total_sd,
            }
        ),
        prediction_path,
        compression="zstd",
    )
    (args.output / "ensemble_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
