#!/usr/bin/env python3
"""Audit target/assay concentration and cross-assay heterogeneity for M14 Kd."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any

import duckdb


def finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Decimal):
        return float(value)
    return value


def rows(connection: duckdb.DuckDBPyConnection, query: str, params: list[str]) -> list[dict[str, Any]]:
    return connection.execute(query, params).fetch_arrow_table().to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--ensemble-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    connection = duckdb.connect(":memory:")
    connection.execute("SET threads=16")
    validation_error = """
    WITH p AS (
      SELECT evidence_id, true_delta_pactivity AS truth,
             ensemble_prediction AS prediction,
             ensemble_prediction - true_delta_pactivity AS residual
      FROM read_parquet(?) WHERE endpoint = 'Kd'
    ), v AS (
      SELECT * FROM read_parquet(?) WHERE standard_type = 'KD'
    )
    SELECT v.*, p.truth, p.prediction, p.residual,
           abs(p.residual) AS absolute_error,
           p.residual * p.residual AS squared_error
    FROM v JOIN p USING (evidence_id)
    """
    overall = rows(
        connection,
        f"""
        WITH joined AS ({validation_error})
        SELECT count(*) AS rows,
               avg(absolute_error) AS mae,
               sqrt(avg(squared_error)) AS rmse,
               avg(residual) AS bias,
               quantile_cont(absolute_error, 0.95) AS absolute_error_p95,
               quantile_cont(absolute_error, 0.99) AS absolute_error_p99,
               avg(CASE WHEN assay_count = 1 THEN 1.0 ELSE 0.0 END) AS single_assay_fraction,
               avg(CASE WHEN delta_std IS NOT NULL AND isfinite(delta_std) THEN 1.0 ELSE 0.0 END) AS finite_delta_std_fraction
        FROM joined
        """,
        [str(args.ensemble_predictions.resolve()), str(args.validation.resolve())],
    )[0]
    target_concentration = rows(
        connection,
        f"""
        WITH joined AS ({validation_error}), totals AS (
          SELECT sum(squared_error) AS total_sse FROM joined
        )
        SELECT target_chembl_id, any_value(target_name) AS target_name,
               count(*) AS rows, avg(absolute_error) AS mae,
               sqrt(avg(squared_error)) AS rmse, avg(residual) AS bias,
               sum(squared_error) / any_value(total_sse) AS sse_fraction
        FROM joined, totals
        GROUP BY target_chembl_id
        ORDER BY sse_fraction DESC
        LIMIT 25
        """,
        [str(args.ensemble_predictions.resolve()), str(args.validation.resolve())],
    )
    assay_concentration = rows(
        connection,
        f"""
        WITH joined AS ({validation_error}), exploded AS (
          SELECT evidence_id, target_chembl_id, target_name,
                 u.assay_id, absolute_error, residual,
                 squared_error / greatest(1, list_count(assay_chembl_ids)) AS allocated_sse
          FROM joined, UNNEST(assay_chembl_ids) AS u(assay_id)
        ), totals AS (
          SELECT sum(allocated_sse) AS total_sse FROM exploded
        )
        SELECT assay_id, any_value(target_chembl_id) AS target_chembl_id,
               any_value(target_name) AS target_name,
               count(DISTINCT evidence_id) AS evidence_rows,
               avg(absolute_error) AS mae, avg(residual) AS bias,
               sum(allocated_sse) / any_value(total_sse) AS sse_fraction
        FROM exploded, totals
        GROUP BY assay_id
        ORDER BY sse_fraction DESC
        LIMIT 30
        """,
        [str(args.ensemble_predictions.resolve()), str(args.validation.resolve())],
    )
    largest_errors = rows(
        connection,
        f"""
        WITH joined AS ({validation_error})
        SELECT evidence_id, target_chembl_id, target_name, assay_chembl_ids,
               fragment_a, fragment_b, context_smiles, truth, prediction,
               residual, absolute_error, assay_count, delta_std, quality_tier
        FROM joined ORDER BY squared_error DESC LIMIT 50
        """,
        [str(args.ensemble_predictions.resolve()), str(args.validation.resolve())],
    )
    cross_assay_summary = rows(
        connection,
        """
        WITH train AS (
          SELECT * FROM read_parquet(?) WHERE standard_type = 'KD'
        ), exploded AS (
          SELECT target_chembl_id, fragment_a, fragment_b, delta_pactivity,
                 u.assay_id
          FROM train, UNNEST(assay_chembl_ids) AS u(assay_id)
        ), transformations AS (
          SELECT target_chembl_id, fragment_a, fragment_b,
                 count(*) AS rows, count(DISTINCT assay_id) AS assay_count,
                 avg(delta_pactivity) AS mean_delta,
                 stddev_samp(delta_pactivity) AS delta_sd,
                 min(delta_pactivity) AS min_delta,
                 max(delta_pactivity) AS max_delta
          FROM exploded
          GROUP BY target_chembl_id, fragment_a, fragment_b
        )
        SELECT count(*) AS transformations,
               sum(CASE WHEN assay_count >= 2 THEN 1 ELSE 0 END) AS multi_assay_transformations,
               avg(CASE WHEN assay_count >= 2 THEN 1.0 ELSE 0.0 END) AS multi_assay_fraction,
               avg(CASE WHEN assay_count >= 2 AND min_delta < -0.3 AND max_delta > 0.3 THEN 1.0 ELSE 0.0 END) AS strong_direction_conflict_fraction_all,
               avg(CASE WHEN assay_count >= 2 THEN delta_sd ELSE NULL END) AS multi_assay_mean_delta_sd,
               quantile_cont(CASE WHEN assay_count >= 2 THEN delta_sd ELSE NULL END, 0.5) AS multi_assay_median_delta_sd,
               quantile_cont(CASE WHEN assay_count >= 2 THEN delta_sd ELSE NULL END, 0.9) AS multi_assay_p90_delta_sd
        FROM transformations
        """,
        [str(args.train.resolve())],
    )[0]
    target_assay_stats = rows(
        connection,
        """
        WITH train AS (
          SELECT * FROM read_parquet(?) WHERE standard_type = 'KD'
            AND target_chembl_id IN ('CHEMBL1741186', 'CHEMBL3553')
        ), exploded AS (
          SELECT target_chembl_id, u.assay_id, delta_pactivity
          FROM train, UNNEST(assay_chembl_ids) AS u(assay_id)
        )
        SELECT target_chembl_id, assay_id, count(*) AS rows,
               avg(delta_pactivity) AS mean_delta,
               stddev_samp(delta_pactivity) AS delta_sd,
               avg(abs(delta_pactivity)) AS mean_absolute_delta
        FROM exploded
        GROUP BY target_chembl_id, assay_id
        HAVING count(*) >= 10
        ORDER BY target_chembl_id, rows DESC
        """,
        [str(args.train.resolve())],
    )
    connection.close()
    report = finite(
        {
            "schema_version": "1.0.0",
            "status": "completed_m14_kd_assay_heterogeneity_audit",
            "development_only": True,
            "validation_kd": overall,
            "target_sse_concentration": target_concentration,
            "assay_sse_concentration": assay_concentration,
            "largest_error_rows": largest_errors,
            "train_cross_assay_transformations": cross_assay_summary,
            "top_target_train_assays": target_assay_stats,
        }
    )
    args.output.mkdir(parents=True)
    (args.output / "kd_assay_heterogeneity.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
