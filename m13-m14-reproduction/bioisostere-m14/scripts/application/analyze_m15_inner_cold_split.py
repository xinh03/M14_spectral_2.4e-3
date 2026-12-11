#!/usr/bin/env python3
"""Audit distribution shift and train-only lookup signal in the M15 inner cold split."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import ks_2samp


def regression(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = prediction - truth
    return {
        "r2": float(1.0 - np.square(residual).sum() / np.square(truth - truth.mean()).sum()),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
    }


def summary(columns: dict[str, list]) -> dict[str, object]:
    delta = np.asarray(columns["delta_pactivity"], dtype=np.float64)
    clusters = np.asarray(columns["sequence_cluster"], dtype=str)
    cluster_counts = np.asarray(list(Counter(clusters).values()), dtype=np.int64)
    delta_std = np.asarray(
        [np.nan if value is None else float(value) for value in columns["delta_std"]]
    )
    assay_count = np.asarray(columns["assay_count"], dtype=np.int64)
    return {
        "rows": len(delta),
        "unique": {
            "sequence_clusters": len(set(clusters)),
            "sequences": len(set(map(str, columns["sequence_sha256"]))),
            "targets": len(set(map(str, columns["target_chembl_id"]))),
            "molecules": len(
                set(map(str, columns["molecule_a_id"]))
                | set(map(str, columns["molecule_b_id"]))
            ),
            "contexts": len(set(map(str, columns["context_smiles"]))),
            "replacements": len(set(map(str, columns["undirected_replacement"]))),
        },
        "endpoint_counts": dict(Counter(map(str, columns["standard_type"]))),
        "quality_tier_counts": dict(Counter(map(str, columns["quality_tier"]))),
        "delta": {
            "mean": float(delta.mean()),
            "std": float(delta.std()),
            "mean_absolute": float(np.abs(delta).mean()),
            "strong_fraction": float(np.mean(np.abs(delta) > 1.0)),
            "quantiles": np.quantile(delta, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
        },
        "cluster_rows": {
            "minimum": int(cluster_counts.min()),
            "median": float(np.median(cluster_counts)),
            "maximum": int(cluster_counts.max()),
            "largest_cluster_fraction": float(cluster_counts.max() / len(delta)),
            "largest_10_cluster_fraction": float(
                np.sort(cluster_counts)[-10:].sum() / len(delta)
            ),
        },
        "label_support": {
            "finite_delta_std_fraction": float(np.isfinite(delta_std).mean()),
            "multi_assay_fraction": float(np.mean(assay_count > 1)),
            "finite_delta_std_median": float(np.nanmedian(delta_std)),
        },
    }


def overlap(train: dict[str, list], validation: dict[str, list]) -> dict[str, object]:
    def values(columns: dict[str, list], key: str) -> set[str]:
        return set(map(str, columns[key]))

    train_molecules = values(train, "molecule_a_id") | values(train, "molecule_b_id")
    validation_molecules = values(validation, "molecule_a_id") | values(
        validation, "molecule_b_id"
    )
    result = {}
    for name, left, right in (
        ("sequence_cluster", values(train, "sequence_cluster"), values(validation, "sequence_cluster")),
        ("sequence", values(train, "sequence_sha256"), values(validation, "sequence_sha256")),
        ("target", values(train, "target_chembl_id"), values(validation, "target_chembl_id")),
        ("molecule", train_molecules, validation_molecules),
        ("context", values(train, "context_smiles"), values(validation, "context_smiles")),
        ("replacement", values(train, "undirected_replacement"), values(validation, "undirected_replacement")),
    ):
        shared = left & right
        result[name] = {
            "shared": len(shared),
            "validation_coverage": float(len(shared) / len(right)) if right else 0.0,
        }
    return result


def lookup_baselines(
    train: dict[str, list], validation: dict[str, list]
) -> dict[str, dict[str, float]]:
    train_truth = np.asarray(train["delta_pactivity"], dtype=np.float64)
    validation_truth = np.asarray(validation["delta_pactivity"], dtype=np.float64)
    endpoint_sum: defaultdict[str, float] = defaultdict(float)
    endpoint_count: Counter[str] = Counter()
    lookup_sum: defaultdict[tuple[str, str], float] = defaultdict(float)
    lookup_count: Counter[tuple[str, str]] = Counter()
    for endpoint, replacement, value in zip(
        map(str, train["standard_type"]),
        map(str, train["undirected_replacement"]),
        train_truth,
    ):
        endpoint_sum[endpoint] += float(value)
        endpoint_count[endpoint] += 1
        key = (endpoint, replacement)
        lookup_sum[key] += float(value)
        lookup_count[key] += 1
    endpoint_mean = {
        endpoint: endpoint_sum[endpoint] / endpoint_count[endpoint]
        for endpoint in endpoint_count
    }
    constant = np.asarray(
        [endpoint_mean[str(value)] for value in validation["standard_type"]]
    )
    replacement = []
    covered = 0
    for endpoint, value in zip(
        map(str, validation["standard_type"]),
        map(str, validation["undirected_replacement"]),
    ):
        key = (endpoint, value)
        if lookup_count[key] >= 5:
            replacement.append(lookup_sum[key] / lookup_count[key])
            covered += 1
        else:
            replacement.append(endpoint_mean[endpoint])
    return {
        "endpoint_mean": regression(validation_truth, constant),
        "endpoint_replacement_mean_min5": {
            **regression(validation_truth, np.asarray(replacement)),
            "covered_fraction": float(covered / len(validation_truth)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    columns = [
        "delta_pactivity",
        "delta_std",
        "assay_count",
        "standard_type",
        "quality_tier",
        "sequence_cluster",
        "sequence_sha256",
        "target_chembl_id",
        "molecule_a_id",
        "molecule_b_id",
        "context_smiles",
        "undirected_replacement",
    ]
    train = pq.read_table(args.split_root / "train_clean.parquet", columns=columns).to_pydict()
    validation = pq.read_table(args.split_root / "validation.parquet", columns=columns).to_pydict()
    train_delta = np.asarray(train["delta_pactivity"], dtype=np.float64)
    validation_delta = np.asarray(validation["delta_pactivity"], dtype=np.float64)
    report = {
        "schema_version": "m15-inner-cold-audit-v1",
        "train": summary(train),
        "validation": summary(validation),
        "overlap": overlap(train, validation),
        "delta_shift": {
            "ks_statistic": float(ks_2samp(train_delta, validation_delta).statistic),
            "standardized_mean_difference": float(
                (validation_delta.mean() - train_delta.mean()) / train_delta.std()
            ),
        },
        "train_only_baselines": lookup_baselines(train, validation),
    }
    args.output.mkdir(parents=True)
    path = args.output / "analysis.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
