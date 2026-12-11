#!/usr/bin/env python3
"""审计 M9 标签噪声、异常值、可学上限与 IID/OOD 分布差异。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


def records(frame) -> list[dict[str, Any]]:
    values = frame.to_dict(orient="records")
    for row in values:
        for key, value in list(row.items()):
            if isinstance(value, np.ndarray):
                row[key] = value.tolist()
            elif isinstance(value, np.generic):
                row[key] = value.item()
            elif isinstance(value, float) and not np.isfinite(value):
                row[key] = None
    return values


def categorical_tv(left: np.ndarray, right: np.ndarray) -> float:
    categories = sorted(set(left.tolist()) | set(right.tolist()))
    left_count = {value: int(np.sum(left == value)) for value in categories}
    right_count = {value: int(np.sum(right == value)) for value in categories}
    return 0.5 * sum(
        abs(left_count[value] / len(left) - right_count[value] / len(right))
        for value in categories
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--s300k",
        type=Path,
        default=Path("data/processed/application/m7/support_sets/S300k.parquet"),
    )
    parser.add_argument(
        "--iid-train",
        type=Path,
        default=Path("data/processed/application/m9/iid_development/iid_train.parquet"),
    )
    parser.add_argument(
        "--iid-validation",
        type=Path,
        default=Path("data/processed/application/m9/iid_development/iid_validation.parquet"),
    )
    parser.add_argument(
        "--capability-test",
        type=Path,
        default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/application/modeling/m9_data_audit/data_noise_audit.json"),
    )
    args = parser.parse_args()
    paths = {
        "S300k": args.s300k.resolve(),
        "iid_train": args.iid_train.resolve(),
        "iid_validation": args.iid_validation.resolve(),
        "sequence_cluster_capability_test": args.capability_test.resolve(),
    }

    con = duckdb.connect()
    con.execute("SET threads=16")
    summaries: dict[str, Any] = {}
    for name, path in paths.items():
        query = f"""
        SELECT count(*) AS row_count,
          avg(delta_pactivity) AS delta_mean,
          stddev_samp(delta_pactivity) AS delta_sd,
          median(delta_pactivity) AS delta_median,
          skewness(delta_pactivity) AS delta_skewness,
          kurtosis(delta_pactivity) AS delta_excess_kurtosis,
          quantile_cont(delta_pactivity,[0.001,0.01,0.05,0.25,0.75,0.95,0.99,0.999]) AS delta_quantiles,
          avg((abs(delta_pactivity)>2)::INTEGER) AS abs_delta_gt_2_rate,
          avg((abs(delta_pactivity)>3)::INTEGER) AS abs_delta_gt_3_rate,
          avg((delta_pactivity=0)::INTEGER) AS exact_zero_rate,
          avg((assay_count=1)::INTEGER) AS single_assay_rate,
          avg(four_class_conflict::INTEGER) AS four_class_conflict_rate,
          avg(raw_sign_conflict::INTEGER) AS raw_sign_conflict_rate,
          avg((quality_tier='Tier1_internal')::INTEGER) AS tier1_rate,
          avg((standard_type='KD')::INTEGER) AS kd_rate,
          avg((least(min_n_a,min_n_b)=1)::INTEGER) AS endpoint_with_single_measurement_rate,
          avg((greatest(max_mad_a,max_mad_b)>0.5)::INTEGER) AS endpoint_mad_gt_0_5_rate,
          avg((least(min_conf_a,min_conf_b)<9)::INTEGER) AS confidence_lt_9_rate,
          median(delta_std) AS delta_std_median,
          quantile_cont(delta_std,0.9) AS delta_std_p90,
          median(abs(delta_pactivity-delta_mean)) AS median_abs_median_mean_gap,
          quantile_cont(abs(delta_pactivity-delta_mean),0.95) AS p95_abs_median_mean_gap
        FROM read_parquet('{path}')
        """
        summaries[name] = records(con.execute(query).fetchdf())[0]

    s300k = paths["S300k"]
    class_counts = records(
        con.execute(
            f"SELECT activity_four_class,count(*) AS row_count FROM read_parquet('{s300k}') GROUP BY 1 ORDER BY 1"
        ).fetchdf()
    )
    endpoint_breakdown = records(
        con.execute(
            f"""
            SELECT standard_type,count(*) AS row_count,stddev_samp(delta_pactivity) AS delta_sd,
              avg((abs(delta_pactivity)>2)::INTEGER) AS abs_delta_gt_2_rate,
              avg((assay_count=1)::INTEGER) AS single_assay_rate,
              avg(four_class_conflict::INTEGER) AS four_class_conflict_rate,
              avg((quality_tier='Tier1_internal')::INTEGER) AS tier1_rate
            FROM read_parquet('{s300k}') GROUP BY 1 ORDER BY 1
            """
        ).fetchdf()
    )
    tier_breakdown = records(
        con.execute(
            f"""
            SELECT quality_tier,count(*) AS row_count,stddev_samp(delta_pactivity) AS delta_sd,
              avg((assay_count=1)::INTEGER) AS single_assay_rate,
              avg(four_class_conflict::INTEGER) AS four_class_conflict_rate,
              avg((least(min_n_a,min_n_b)=1)::INTEGER) AS endpoint_single_measurement_rate,
              avg((greatest(max_mad_a,max_mad_b)>0.5)::INTEGER) AS endpoint_mad_gt_0_5_rate
            FROM read_parquet('{s300k}') GROUP BY 1 ORDER BY 1
            """
        ).fetchdf()
    )
    tail_breakdown = records(
        con.execute(
            f"""
            SELECT CASE WHEN abs(delta_pactivity)>3 THEN 'abs_delta_gt_3'
                        WHEN abs(delta_pactivity)>2 THEN 'abs_delta_2_to_3'
                        ELSE 'abs_delta_le_2' END AS tail_bin,
              count(*) AS row_count,
              avg((assay_count=1)::INTEGER) AS single_assay_rate,
              avg(four_class_conflict::INTEGER) AS four_class_conflict_rate,
              avg((least(min_n_a,min_n_b)=1)::INTEGER) AS endpoint_single_measurement_rate,
              avg((greatest(max_mad_a,max_mad_b)>0.5)::INTEGER) AS endpoint_mad_gt_0_5_rate,
              avg((least(min_conf_a,min_conf_b)<9)::INTEGER) AS confidence_lt_9_rate
            FROM read_parquet('{s300k}') GROUP BY 1 ORDER BY 1
            """
        ).fetchdf()
    )
    repeated_assay = records(
        con.execute(
            f"""
            SELECT count(*) AS repeated_row_count,
              avg(delta_std*delta_std) AS mean_between_assay_variance,
              avg(delta_std*delta_std/assay_row_count) AS mean_mean_estimator_variance,
              var_samp(delta_pactivity) AS observed_label_variance,
              avg((delta_q25<=0 AND delta_q75>=0)::INTEGER) AS iqr_crosses_zero_rate,
              avg((((delta_q25<=-1 AND delta_q75>=-1) OR
                    (delta_q25<=0 AND delta_q75>=0) OR
                    (delta_q25<=1 AND delta_q75>=1)))::INTEGER) AS iqr_crosses_any_class_boundary_rate
            FROM read_parquet('{s300k}') WHERE delta_std IS NOT NULL
            """
        ).fetchdf()
    )[0]
    label_variance = repeated_assay["observed_label_variance"]
    repeated_assay["approx_r2_ceiling_mean_aggregation"] = max(
        0.0,
        1.0 - repeated_assay["mean_mean_estimator_variance"] / label_variance,
    )
    repeated_assay["approx_r2_ceiling_raw_between_assay"] = max(
        0.0,
        1.0 - repeated_assay["mean_between_assay_variance"] / label_variance,
    )
    repeated_assay["ceiling_warning_zh"] = (
        "仅基于有重复 assay 的子集，且标签实际取中位数；这是噪声量级诊断，不是严格可达上限。"
    )

    context_dependence = {}
    for key, group_columns in {
        "target_endpoint_replacement": [
            "sequence_sha256",
            "standard_type",
            "undirected_replacement",
        ],
        "target_endpoint_replacement_context": [
            "sequence_sha256",
            "standard_type",
            "undirected_replacement",
            "context_smiles",
        ],
    }.items():
        group_sql = ",".join(group_columns)
        query = f"""
        WITH grouped AS (
          SELECT {group_sql},count(*) AS n,stddev_samp(delta_pactivity) AS within_sd,
            min(delta_pactivity) AS minimum,max(delta_pactivity) AS maximum
          FROM read_parquet('{s300k}') GROUP BY ALL HAVING count(*)>=2
        )
        SELECT count(*) AS group_count,coalesce(sum(n),0) AS covered_rows,
          median(within_sd) AS median_within_sd,quantile_cont(within_sd,0.9) AS p90_within_sd,
          avg((minimum<0 AND maximum>0)::INTEGER) AS sign_flip_rate,
          avg((minimum<-1 AND maximum>1)::INTEGER) AS strong_class_flip_rate
        FROM grouped
        """
        context_dependence[key] = records(con.execute(query).fetchdf())[0]

    distribution_tests: dict[str, Any] = {}
    reference_path = paths["iid_train"]
    reference = pq.read_table(
        reference_path,
        columns=["delta_pactivity", "quality_tier", "standard_type", "activity_four_class"],
    )
    reference_delta = reference["delta_pactivity"].to_numpy(zero_copy_only=False)
    for name in ("iid_validation", "sequence_cluster_capability_test"):
        comparison = pq.read_table(
            paths[name],
            columns=["delta_pactivity", "quality_tier", "standard_type", "activity_four_class"],
        )
        comparison_delta = comparison["delta_pactivity"].to_numpy(zero_copy_only=False)
        ks = ks_2samp(reference_delta, comparison_delta)
        pooled_sd = np.sqrt((reference_delta.var() + comparison_delta.var()) / 2)
        distribution_tests[name] = {
            "delta_ks_statistic": float(ks.statistic),
            "delta_ks_pvalue": float(ks.pvalue),
            "delta_standardized_mean_difference": float(
                (comparison_delta.mean() - reference_delta.mean()) / pooled_sd
            ),
            "quality_tier_total_variation": categorical_tv(
                np.asarray(reference["quality_tier"].to_pylist(), dtype=object),
                np.asarray(comparison["quality_tier"].to_pylist(), dtype=object),
            ),
            "endpoint_total_variation": categorical_tv(
                np.asarray(reference["standard_type"].to_pylist(), dtype=object),
                np.asarray(comparison["standard_type"].to_pylist(), dtype=object),
            ),
            "four_class_total_variation": categorical_tv(
                np.asarray(reference["activity_four_class"].to_pylist(), dtype=object),
                np.asarray(comparison["activity_four_class"].to_pylist(), dtype=object),
            ),
        }

    con.close()
    result = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in paths.items()
        },
        "dataset_summaries": summaries,
        "s300k_class_counts": class_counts,
        "s300k_endpoint_breakdown": endpoint_breakdown,
        "s300k_quality_tier_breakdown": tier_breakdown,
        "s300k_tail_breakdown": tail_breakdown,
        "repeated_assay_noise_scale": repeated_assay,
        "context_dependence": context_dependence,
        "distribution_tests_against_iid_train": distribution_tests,
        "interpretation_contract_zh": {
            "iid_validation": "同分布开发集，可用于选择 epoch/架构/超参数",
            "sequence_cluster_capability_test": "分布外能力测试；仅在模型冻结后运行",
            "single_assay": "缺少跨 assay 重复证据，不等价于错误标签，但无法估计跨 assay 稳定性",
            "tail": "异常尾部需保留用于真实效应学习；训练中使用稳健损失和证据权重，不直接删标签",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
