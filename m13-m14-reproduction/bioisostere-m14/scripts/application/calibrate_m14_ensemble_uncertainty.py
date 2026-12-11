#!/usr/bin/env python3
"""Audit and calibrate B5 ensemble uncertainty on a frozen development split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtr

from bioisostere_pipeline.modeling.endpoint_tasks import ORDINAL_FIVE_CLASS_NAMES
from bioisostere_pipeline.modeling.metrics import (
    ordinal_classification_metrics,
    probabilistic_classification_metrics,
    regression_metrics,
)


def split_mask(evidence_ids: np.ndarray) -> np.ndarray:
    return np.asarray(
        [hashlib.sha256(value.encode("utf-8")).digest()[0] < 128 for value in evidence_ids],
        dtype=bool,
    )


def gaussian_metrics(
    truth: np.ndarray, mean: np.ndarray, sigma: np.ndarray
) -> dict[str, float]:
    residual = truth - mean
    result = {
        "gaussian_nll": float(
            np.mean(
                0.5
                * (
                    math.log(2.0 * math.pi)
                    + 2.0 * np.log(sigma)
                    + (residual / sigma) ** 2
                )
            )
        ),
        "mean_sigma": float(sigma.mean()),
        "standardized_residual_rmse": float(np.sqrt(np.mean((residual / sigma) ** 2))),
    }
    for level, quantile in ((80, 1.2815515655446004), (95, 1.959963984540054)):
        half_width = quantile * sigma
        result[f"coverage_{level}"] = float(np.mean(np.abs(residual) <= half_width))
        result[f"mean_interval_width_{level}"] = float(np.mean(2.0 * half_width))
    return result


def ordinal_truth(values: np.ndarray) -> np.ndarray:
    return np.select(
        [values < -1.0, values < -0.3, values <= 0.3, values <= 1.0],
        [0, 1, 2, 3],
        default=4,
    ).astype(np.int64)


def normal_bin_probabilities(mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    boundaries = np.asarray([-1.0, -0.3, 0.3, 1.0])
    cdf = ndtr((boundaries[None, :] - mean[:, None]) / sigma[:, None])
    probabilities = np.column_stack(
        [cdf[:, 0], cdf[:, 1] - cdf[:, 0], cdf[:, 2] - cdf[:, 1], cdf[:, 3] - cdf[:, 2], 1.0 - cdf[:, 3]]
    )
    probabilities = np.clip(probabilities, 1e-12, None)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    rank = min(len(scores), int(math.ceil((len(scores) + 1) * level)))
    return float(np.partition(scores, rank - 1)[rank - 1])


def risk_at_coverage(
    truth: np.ndarray, prediction: np.ndarray, uncertainty: np.ndarray
) -> dict[str, float]:
    order = np.argsort(uncertainty, kind="stable")
    result = {}
    for coverage in (0.25, 0.50, 0.75, 1.0):
        selected = order[: max(1, int(round(len(order) * coverage)))]
        result[f"mae_at_{coverage:.2f}_coverage"] = float(
            np.abs(prediction[selected] - truth[selected]).mean()
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    table = pq.read_table(args.predictions).to_pydict()
    evidence_ids = np.asarray(table["evidence_id"], dtype=str)
    endpoint = np.asarray(table["endpoint"], dtype=str)
    truth = np.asarray(table["true_delta_pactivity"], dtype=np.float64)
    mean = np.asarray(table["ensemble_prediction"], dtype=np.float64)
    sigma = np.asarray(table["ensemble_total_sd"], dtype=np.float64)
    calibration = split_mask(evidence_ids)
    evaluation = ~calibration
    calibrated_sigma = sigma.copy()
    scale_factors = {}
    conformal = {}
    for name in ("Ki", "Kd"):
        selected = calibration & (endpoint == name)
        factor = float(
            np.sqrt(np.mean(((truth[selected] - mean[selected]) / sigma[selected]) ** 2))
        )
        scale_factors[name] = factor
        calibrated_sigma[endpoint == name] *= factor
        normalized_error = np.abs(truth[selected] - mean[selected]) / sigma[selected]
        conformal[name] = {
            str(level): conformal_quantile(normalized_error, level)
            for level in (0.80, 0.95)
        }

    regression = {"all": regression_metrics(truth[evaluation], mean[evaluation])}
    uncertainty = {}
    conformal_evaluation = {}
    classification = {}
    for name, mask in {
        "all": evaluation,
        "Ki": evaluation & (endpoint == "Ki"),
        "Kd": evaluation & (endpoint == "Kd"),
    }.items():
        regression[name] = regression_metrics(truth[mask], mean[mask])
        uncertainty[name] = {
            "uncalibrated": gaussian_metrics(truth[mask], mean[mask], sigma[mask]),
            "scaled": gaussian_metrics(
                truth[mask], mean[mask], calibrated_sigma[mask]
            ),
        }
        truth_class = ordinal_truth(truth[mask])
        probabilities = normal_bin_probabilities(mean[mask], calibrated_sigma[mask])
        classification[name] = {
            "hard": ordinal_classification_metrics(
                truth_class,
                probabilities.argmax(axis=1),
                class_names=ORDINAL_FIVE_CLASS_NAMES,
            ),
            "probability": probabilistic_classification_metrics(
                truth_class,
                probabilities,
                class_names=ORDINAL_FIVE_CLASS_NAMES,
            ),
        }
        conformal_evaluation[name] = {}
        for level in (0.80, 0.95):
            if name == "all":
                half_width = np.asarray(
                    [conformal[value][str(level)] for value in endpoint[mask]]
                ) * sigma[mask]
            else:
                half_width = conformal[name][str(level)] * sigma[mask]
            conformal_evaluation[name][str(level)] = {
                "coverage": float(np.mean(np.abs(truth[mask] - mean[mask]) <= half_width)),
                "mean_interval_width": float(np.mean(2.0 * half_width)),
            }

    balanced_r2 = 0.65 * regression["Ki"]["r2"] + 0.35 * regression["Kd"]["r2"]
    balanced_macro_f1 = 0.5 * (
        classification["Ki"]["hard"]["macro_f1"]
        + classification["Kd"]["hard"]["macro_f1"]
    )
    report = {
        "schema_version": "1.0.0",
        "status": "completed_development_only_outer_evaluation_calibration",
        "development_only": True,
        "split": {
            "method": "sha256(evidence_id)[0] < 128",
            "calibration_rows": int(calibration.sum()),
            "evaluation_rows": int(evaluation.sum()),
        },
        "scale_factors": scale_factors,
        "conformal_normalized_residual_quantiles": conformal,
        "regression": regression,
        "endpoint_balanced_r2": float(balanced_r2),
        "classification": classification,
        "endpoint_balanced_macro_f1": float(balanced_macro_f1),
        "uncertainty": uncertainty,
        "conformal_evaluation": conformal_evaluation,
        "risk_at_coverage": risk_at_coverage(
            truth[evaluation], mean[evaluation], calibrated_sigma[evaluation]
        ),
        "scaled_sigma_absolute_error_pearson": float(
            np.corrcoef(
                calibrated_sigma[evaluation],
                np.abs(mean[evaluation] - truth[evaluation]),
            )[0, 1]
        ),
    }
    args.output.mkdir(parents=True)
    (args.output / "calibration_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
