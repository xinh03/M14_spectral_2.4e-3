#!/usr/bin/env python3
"""Evaluate leakage-safe train-only hierarchical evidence priors for M14."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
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


def split_mask(evidence_ids: np.ndarray) -> np.ndarray:
    return np.asarray(
        [hashlib.sha256(value.encode("utf-8")).digest()[0] < 128 for value in evidence_ids],
        dtype=bool,
    )


def evidence_features(train: Path, validation: Path) -> pa.Table:
    connection = duckdb.connect(":memory:")
    connection.execute("SET threads=16")
    query = """
    WITH
    train AS (
      SELECT * FROM read_parquet(?)
    ),
    validation AS (
      SELECT * FROM read_parquet(?)
    ),
    endpoint_mean AS (
      SELECT standard_type, count(*) AS endpoint_n,
             avg(delta_pactivity) AS endpoint_mean
      FROM train GROUP BY standard_type
    ),
    target_endpoint AS (
      SELECT target_chembl_id, standard_type, count(*) AS te_n,
             avg(delta_pactivity) AS te_mean
      FROM train GROUP BY target_chembl_id, standard_type
    ),
    endpoint_transform AS (
      SELECT standard_type, fragment_a, fragment_b, count(*) AS et_n,
             avg(delta_pactivity) AS et_mean
      FROM train GROUP BY standard_type, fragment_a, fragment_b
    ),
    target_transform AS (
      SELECT target_chembl_id, standard_type, fragment_a, fragment_b,
             count(*) AS tt_n, avg(delta_pactivity) AS tt_mean
      FROM train
      GROUP BY target_chembl_id, standard_type, fragment_a, fragment_b
    ),
    target_context_transform AS (
      SELECT target_chembl_id, standard_type, context_smiles,
             fragment_a, fragment_b, count(*) AS tct_n,
             avg(delta_pactivity) AS tct_mean
      FROM train
      GROUP BY target_chembl_id, standard_type, context_smiles,
               fragment_a, fragment_b
    ),
    target_scaffold AS (
      SELECT target_chembl_id, standard_type, scaffold_a, scaffold_b,
             count(*) AS ts_n, avg(delta_pactivity) AS ts_mean
      FROM train
      GROUP BY target_chembl_id, standard_type, scaffold_a, scaffold_b
    )
    SELECT v.evidence_id,
           e.endpoint_n, e.endpoint_mean,
           te.te_n, te.te_mean,
           et.et_n, et.et_mean,
           tt.tt_n, tt.tt_mean,
           tct.tct_n, tct.tct_mean,
           ts.ts_n, ts.ts_mean
    FROM validation v
    LEFT JOIN endpoint_mean e USING (standard_type)
    LEFT JOIN target_endpoint te USING (target_chembl_id, standard_type)
    LEFT JOIN endpoint_transform et USING (standard_type, fragment_a, fragment_b)
    LEFT JOIN target_transform tt
      USING (target_chembl_id, standard_type, fragment_a, fragment_b)
    LEFT JOIN target_context_transform tct
      USING (target_chembl_id, standard_type, context_smiles, fragment_a, fragment_b)
    LEFT JOIN target_scaffold ts
      USING (target_chembl_id, standard_type, scaffold_a, scaffold_b)
    """
    table = connection.execute(
        query, [str(train.resolve()), str(validation.resolve())]
    ).fetch_arrow_table()
    connection.close()
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--ensemble-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    prediction_table = pq.read_table(args.ensemble_predictions).to_pydict()
    evidence_ids = np.asarray(prediction_table["evidence_id"], dtype=str)
    endpoint = np.asarray(prediction_table["endpoint"], dtype=str)
    truth = np.asarray(prediction_table["true_delta_pactivity"], dtype=np.float64)
    baseline = np.asarray(prediction_table["ensemble_prediction"], dtype=np.float64)
    feature_table = evidence_features(args.train, args.validation).to_pydict()
    feature_ids = np.asarray(feature_table["evidence_id"], dtype=str)
    if len(set(feature_ids)) != len(feature_ids):
        raise RuntimeError("validation evidence_id is not unique")
    index = {value: position for position, value in enumerate(feature_ids)}
    if set(index) != set(evidence_ids):
        raise RuntimeError("evidence prior join rows differ from ensemble predictions")
    order = np.asarray([index[value] for value in evidence_ids], dtype=np.int64)

    def values(name: str, *, count: bool = False) -> np.ndarray:
        result = np.asarray(feature_table[name], dtype=np.float64)[order]
        return np.nan_to_num(result, nan=0.0) if count else result

    endpoint_mean = values("endpoint_mean")
    te_mean = values("te_mean")
    te_mean = np.where(np.isfinite(te_mean), te_mean, endpoint_mean)
    specifications = {
        "endpoint_transform": (values("et_n", count=True), values("et_mean"), endpoint_mean),
        "target_transform": (values("tt_n", count=True), values("tt_mean"), te_mean),
        "target_context_transform": (
            values("tct_n", count=True), values("tct_mean"),
            np.where(np.isfinite(values("tt_mean")), values("tt_mean"), te_mean),
        ),
        "target_scaffold": (values("ts_n", count=True), values("ts_mean"), te_mean),
    }
    calibration = split_mask(evidence_ids)
    evaluation = ~calibration
    masks = {
        "all": np.ones(len(truth), dtype=bool),
        "Ki": endpoint == "Ki",
        "Kd": endpoint == "Kd",
    }
    baseline_metrics = {
        split: {
            name: metrics(truth[selected & mask], baseline[selected & mask])
            for name, mask in masks.items()
        }
        for split, selected in (("calibration", calibration), ("evaluation", evaluation))
    }
    alphas = (1.0, 3.0, 10.0, 30.0, 100.0)
    betas = (1.0, 3.0, 10.0, 30.0, 100.0)
    gammas = (0.25, 0.50, 0.75, 1.0)
    trials = []
    predictions: dict[tuple[str, float, float, float], np.ndarray] = {}
    for name, (count, local_mean, parent_mean) in specifications.items():
        local = np.where(np.isfinite(local_mean), local_mean, parent_mean)
        for alpha in alphas:
            prior = (count * local + alpha * parent_mean) / (count + alpha)
            for beta in betas:
                support_weight = count / (count + beta)
                for gamma in gammas:
                    prediction = baseline + gamma * support_weight * (prior - baseline)
                    key = (name, alpha, beta, gamma)
                    predictions[key] = prediction
                    cal_all = metrics(truth[calibration], prediction[calibration])
                    cal_kd = metrics(
                        truth[calibration & masks["Kd"]],
                        prediction[calibration & masks["Kd"]],
                    )
                    trials.append(
                        {
                            "key": key,
                            "calibration_all": cal_all,
                            "calibration_kd": cal_kd,
                        }
                    )

    best_overall = max(
        trials,
        key=lambda row: (
            row["calibration_all"]["r2"],
            -row["calibration_all"]["mae"],
        ),
    )
    base_cal_all = baseline_metrics["calibration"]["all"]
    base_cal_kd = baseline_metrics["calibration"]["Kd"]
    eligible = [
        row
        for row in trials
        if row["calibration_all"]["r2"] >= base_cal_all["r2"] - 0.002
        and row["calibration_kd"]["mae"] <= base_cal_kd["mae"] + 0.003
    ]
    best_kd = max(
        eligible or trials,
        key=lambda row: (
            row["calibration_kd"]["r2"],
            -row["calibration_kd"]["mae"],
        ),
    )
    best_mae = min(
        trials,
        key=lambda row: (
            row["calibration_all"]["mae"],
            -row["calibration_all"]["r2"],
        ),
    )

    def selection_report(row: dict[str, object]) -> dict[str, object]:
        key = row["key"]
        assert isinstance(key, tuple)
        prediction = predictions[key]
        return {
            "configuration": {
                "prior": key[0], "alpha": key[1], "beta": key[2], "gamma": key[3]
            },
            "calibration_all": row["calibration_all"],
            "calibration_kd": row["calibration_kd"],
            "evaluation": {
                name: metrics(truth[evaluation & mask], prediction[evaluation & mask])
                for name, mask in masks.items()
            },
        }

    feature_summary = {
        name: {
            "matched_fraction_all": float(np.mean(count > 0)),
            "matched_fraction_ki": float(np.mean(count[masks["Ki"]] > 0)),
            "matched_fraction_kd": float(np.mean(count[masks["Kd"]] > 0)),
            "matched_count_median_nonzero": float(np.median(count[count > 0]))
            if np.any(count > 0)
            else 0.0,
        }
        for name, (count, _, _) in specifications.items()
    }
    report = {
        "schema_version": "1.0.0",
        "status": "completed_train_only_evidence_prior_development_evaluation",
        "development_only": True,
        "leakage_contract": "all evidence statistics use train_clean only; validation labels only select on calibration half",
        "split": {
            "method": "sha256(evidence_id)[0] < 128",
            "calibration_rows": int(calibration.sum()),
            "evaluation_rows": int(evaluation.sum()),
        },
        "baseline": baseline_metrics,
        "feature_summary": feature_summary,
        "trial_count": len(trials),
        "selected": {
            "overall_r2": selection_report(best_overall),
            "overall_mae": selection_report(best_mae),
            "kd_r2_with_noninferiority": selection_report(best_kd),
        },
    }
    args.output.mkdir(parents=True)
    feature_path = args.output / "validation_evidence_prior_features.parquet"
    output_columns: dict[str, pa.Array] = {"evidence_id": pa.array(evidence_ids)}
    for name, (count, mean, _) in specifications.items():
        output_columns[f"{name}_count"] = pa.array(count)
        output_columns[f"{name}_mean"] = pa.array(mean)
    pq.write_table(pa.table(output_columns), feature_path, compression="zstd")
    (args.output / "evidence_prior_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
