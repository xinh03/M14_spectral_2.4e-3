#!/usr/bin/env python3
"""Audit B0/B1/B4 oracle headroom and leakage-safe convex blends."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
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


def calibration_mask(evidence_ids: np.ndarray) -> np.ndarray:
    return np.asarray(
        [hashlib.sha256(value.encode("utf-8")).digest()[0] < 128 for value in evidence_ids],
        dtype=bool,
    )


def select_convex_blend(
    truth: np.ndarray,
    predictions: np.ndarray,
    calibration: np.ndarray,
    *,
    objective: str,
    model_names: tuple[str, str, str],
) -> tuple[np.ndarray, dict[str, object]]:
    candidates: list[tuple[float, tuple[float, float, float]]] = []
    for b0_weight_int in range(11):
        for b1_weight_int in range(11 - b0_weight_int):
            weights = np.asarray(
                [
                    b0_weight_int / 10.0,
                    b1_weight_int / 10.0,
                    (10 - b0_weight_int - b1_weight_int) / 10.0,
                ]
            )
            blended = weights @ predictions[:, calibration]
            score = metrics(truth[calibration], blended)[objective]
            candidates.append((float(score), tuple(float(x) for x in weights)))
    best_score, best_weights = (
        min(candidates, key=lambda item: item[0])
        if objective in {"mae", "rmse"}
        else max(candidates, key=lambda item: item[0])
    )
    weights_array = np.asarray(best_weights)
    return weights_array @ predictions, {
        "objective": objective,
        "calibration_score": best_score,
        "weights": dict(zip(model_names, best_weights)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-b1", type=Path, required=True)
    parser.add_argument("--b1-b4", "--b1-third", dest="b1_third", type=Path, required=True)
    parser.add_argument("--third-name", choices=["b4", "b5"], default="b4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    first = pq.read_table(args.b0_b1).to_pydict()
    second = pq.read_table(args.b1_third).to_pydict()
    evidence_ids = np.asarray(first["evidence_id"], dtype=str)
    truth = np.asarray(first["true_delta_pactivity"], dtype=np.float64)
    if not np.array_equal(evidence_ids, np.asarray(second["evidence_id"], dtype=str)):
        raise RuntimeError("paired prediction evidence_id order differs")
    if not np.array_equal(
        truth, np.asarray(second["true_delta_pactivity"], dtype=np.float64)
    ):
        raise RuntimeError("paired prediction truth differs")
    b0 = np.asarray(first["b0_prediction"], dtype=np.float64)
    b1 = np.asarray(first["b1_prediction"], dtype=np.float64)
    repeated_b1 = np.asarray(second["b0_prediction"], dtype=np.float64)
    third = np.asarray(second["b1_prediction"], dtype=np.float64)
    repeated_b1_difference = np.abs(b1 - repeated_b1)
    repeated_inference_tolerance = 2.0e-5
    if float(repeated_b1_difference.max()) > repeated_inference_tolerance:
        raise RuntimeError(
            "B1 repeated inference exceeds BF16 audit tolerance: "
            f"{repeated_b1_difference.max()}"
        )
    predictions = np.stack([b0, b1, third])
    model_names = ("b0", "b1", args.third_name)
    endpoint = np.asarray(first["endpoint"], dtype=str)
    calibration = calibration_mask(evidence_ids)
    evaluation = ~calibration

    absolute_errors = np.abs(predictions - truth)
    oracle_choice = np.argmin(absolute_errors, axis=0)
    oracle = predictions[oracle_choice, np.arange(len(truth))]
    report: dict[str, object] = {
        "schema_version": "1.0.0",
        "status": "completed_development_validation_three_way_analysis",
        "split": {
            "method": "sha256(evidence_id)[0] < 128",
            "calibration_rows": int(calibration.sum()),
            "evaluation_rows": int(evaluation.sum()),
        },
        "repeated_b1_inference_audit": {
            "bitwise_equal": bool(np.array_equal(b1, repeated_b1)),
            "nonexact_rows": int(np.count_nonzero(repeated_b1_difference)),
            "max_absolute_difference": float(repeated_b1_difference.max()),
            "mean_absolute_difference": float(repeated_b1_difference.mean()),
            "acceptance_tolerance": repeated_inference_tolerance,
        },
        "full_validation": {
            "b0": metrics(truth, b0),
            "b1": metrics(truth, b1),
            args.third_name: metrics(truth, third),
            "oracle": metrics(truth, oracle),
            "oracle_choice_fraction": {
                name: float(np.mean(oracle_choice == index))
                for index, name in enumerate(model_names)
            },
        },
        "evaluation": {},
    }
    evaluation_report = report["evaluation"]
    assert isinstance(evaluation_report, dict)
    for name, prediction in (("b0", b0), ("b1", b1), (args.third_name, third)):
        evaluation_report[name] = metrics(truth[evaluation], prediction[evaluation])
    evaluation_report["oracle"] = metrics(truth[evaluation], oracle[evaluation])
    for objective in ("r2", "mae"):
        blended, selection = select_convex_blend(
            truth,
            predictions,
            calibration,
            objective=objective,
            model_names=model_names,
        )
        selection["evaluation"] = metrics(truth[evaluation], blended[evaluation])
        selection["full_validation"] = metrics(truth, blended)
        evaluation_report[f"calibration_selected_convex_blend_{objective}"] = selection
    evaluation_report["by_endpoint"] = {
        name: {
            model: metrics(truth[evaluation & (endpoint == name)], prediction[evaluation & (endpoint == name)])
            for model, prediction in (("b0", b0), ("b1", b1), (args.third_name, third), ("oracle", oracle))
        }
        for name in ("Ki", "Kd")
    }
    args.output.mkdir(parents=True)
    (args.output / "three_way_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
