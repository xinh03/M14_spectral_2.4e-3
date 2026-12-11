#!/usr/bin/env python3
"""Fit a nested-calibration ridge stacker for B0/B1/B5 predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def score(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - truth
    denominator = np.sum((truth - truth.mean()) ** 2)
    return {
        "rows": len(truth),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denominator),
    }


def digest_bytes(evidence_ids: np.ndarray) -> np.ndarray:
    return np.asarray(
        [list(hashlib.sha256(value.encode("utf-8")).digest()[:2]) for value in evidence_ids],
        dtype=np.uint8,
    )


def features(
    predictions: np.ndarray,
    sigmas: np.ndarray,
    endpoint: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    b0, b1, b5 = predictions
    s0, s1, s5 = sigmas
    kd = (endpoint == "Kd").astype(np.float64)
    columns = [
        b0, b1, b5,
        np.abs(b0), np.abs(b1), np.abs(b5),
        b0**2, b1**2, b5**2,
        s0, s1, s5,
        np.abs(b0 - b1), np.abs(b0 - b5), np.abs(b1 - b5),
        kd,
        kd * b0, kd * b1, kd * b5,
        kd * np.abs(b0), kd * np.abs(b1), kd * np.abs(b5),
    ]
    names = [
        "b0", "b1", "b5",
        "abs_b0", "abs_b1", "abs_b5",
        "b0_squared", "b1_squared", "b5_squared",
        "b0_sigma", "b1_sigma", "b5_sigma",
        "abs_b0_minus_b1", "abs_b0_minus_b5", "abs_b1_minus_b5",
        "is_kd",
        "kd_b0", "kd_b1", "kd_b5",
        "kd_abs_b0", "kd_abs_b1", "kd_abs_b5",
    ]
    return np.column_stack(columns), names


def fit_ridge(
    matrix: np.ndarray,
    truth: np.ndarray,
    selected: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray | float]:
    train = matrix[selected]
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (train - center) / scale
    design = np.column_stack([np.ones(len(train)), standardized])
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ truth[selected],
    )
    return {"center": center, "scale": scale, "coefficients": coefficients}


def predict_ridge(model: dict[str, np.ndarray | float], matrix: np.ndarray) -> np.ndarray:
    standardized = (matrix - model["center"]) / model["scale"]
    design = np.column_stack([np.ones(len(matrix)), standardized])
    return design @ model["coefficients"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-b1", type=Path, required=True)
    parser.add_argument("--b1-b5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    first = pq.read_table(args.b0_b1).to_pydict()
    second = pq.read_table(args.b1_b5).to_pydict()
    evidence_ids = np.asarray(first["evidence_id"], dtype=str)
    if not np.array_equal(evidence_ids, np.asarray(second["evidence_id"], dtype=str)):
        raise RuntimeError("evidence_id order differs")
    truth = np.asarray(first["true_delta_pactivity"], dtype=np.float64)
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
    endpoint = np.asarray(first["endpoint"], dtype=str)
    matrix, feature_names = features(predictions, sigmas, endpoint)
    digest = digest_bytes(evidence_ids)
    calibration = digest[:, 0] < 128
    evaluation = ~calibration
    inner_fit = calibration & (digest[:, 1] < 128)
    inner_tune = calibration & ~inner_fit
    alphas = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
    trials = []
    for alpha in alphas:
        model = fit_ridge(matrix, truth, inner_fit, alpha)
        prediction = predict_ridge(model, matrix)
        trials.append({"alpha": alpha, "inner_tune": score(truth[inner_tune], prediction[inner_tune])})

    selections = {}
    for objective, reverse in (("r2", True), ("mae", False)):
        selected_trial = sorted(
            trials,
            key=lambda row: row["inner_tune"][objective],
            reverse=reverse,
        )[0]
        model = fit_ridge(matrix, truth, calibration, float(selected_trial["alpha"]))
        prediction = predict_ridge(model, matrix)
        coefficients = np.asarray(model["coefficients"])
        selections[objective] = {
            "selected_alpha": selected_trial["alpha"],
            "inner_tune": selected_trial["inner_tune"],
            "evaluation": score(truth[evaluation], prediction[evaluation]),
            "evaluation_by_endpoint": {
                name: score(
                    truth[evaluation & (endpoint == name)],
                    prediction[evaluation & (endpoint == name)],
                )
                for name in ("Ki", "Kd")
            },
            "intercept": float(coefficients[0]),
            "standardized_coefficients": {
                name: float(value)
                for name, value in zip(feature_names, coefficients[1:])
            },
        }
    report = {
        "schema_version": "1.0.0",
        "status": "completed_nested_calibration_stacking_analysis",
        "development_only": True,
        "split": {
            "outer_calibration_rows": int(calibration.sum()),
            "outer_evaluation_rows": int(evaluation.sum()),
            "inner_fit_rows": int(inner_fit.sum()),
            "inner_tune_rows": int(inner_tune.sum()),
            "method": "SHA256 evidence_id byte 0 outer, byte 1 inner",
        },
        "feature_names": feature_names,
        "alpha_trials": trials,
        "selections": selections,
    }
    args.output.mkdir(parents=True)
    (args.output / "stacking_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
