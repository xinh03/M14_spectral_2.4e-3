#!/usr/bin/env python3
"""Build a label-independent sequence-cluster inner split from M14 train only."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from bioisostere_pipeline.modeling.data import sha256_file


SEED = 20260821


def assignment(cluster: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"m15|{SEED}|{cluster}".encode()).hexdigest()
    unit = int(digest, 16) / 2**256
    if unit < 0.10:
        return "validation", digest
    if unit < 0.20:
        return "test", digest
    return "train_clean", digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)

    table = pq.read_table(source, memory_map=False)
    if "sequence_cluster" not in table.column_names:
        raise ValueError("input is missing sequence_cluster")
    clusters = sorted({str(value) for value in table["sequence_cluster"].to_pylist()})
    assigned = {cluster: assignment(cluster) for cluster in clusters}

    output.mkdir(parents=True)
    artifacts = {}
    partition_clusters: dict[str, set[str]] = {}
    cluster_values = table["sequence_cluster"]
    for partition in ("train_clean", "validation", "test"):
        selected_clusters = {
            cluster for cluster, (name, _) in assigned.items() if name == partition
        }
        partition_clusters[partition] = selected_clusters
        mask = pc.is_in(
            cluster_values,
            value_set=pa.array(sorted(selected_clusters), type=pa.string()),
        )
        selected = table.filter(mask)
        if selected.num_rows == 0:
            raise RuntimeError(f"empty partition: {partition}")
        path = output / f"{partition}.parquet"
        pq.write_table(selected, path, compression="zstd")
        artifacts[partition] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": selected.num_rows,
            "clusters": len(selected_clusters),
            "endpoint_counts": {
                str(row["values"]): int(row["counts"])
                for row in pc.value_counts(selected["standard_type"]).to_pylist()
            },
        }

    if any(
        partition_clusters[left] & partition_clusters[right]
        for left, right in (
            ("train_clean", "test"),
            ("train_clean", "validation"),
            ("test", "validation"),
        )
    ):
        raise RuntimeError("sequence cluster overlap across inner partitions")

    assignments = output / "cluster_assignments.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sequence_cluster": cluster,
                    "inner_partition": assigned[cluster][0],
                    "assignment_sha256": assigned[cluster][1],
                }
                for cluster in clusters
            ]
        ),
        assignments,
        compression="zstd",
    )
    manifest = {
        "schema_version": "m15-inner-sequence-cluster-v1",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "development_only": True,
        "derivation": "current_m14_train_only_label_independent_sequence_cluster_sha256",
        "seed": SEED,
        "formula": 'u=int(SHA256("m15|20260821|"+sequence_cluster),16)/2**256',
        "thresholds": {
            "validation": [0.0, 0.10],
            "test": [0.10, 0.20],
            "train_clean": [0.20, 1.0],
        },
        "input": {"path": str(source), "sha256": sha256_file(source), "rows": table.num_rows},
        "artifacts": artifacts,
        "assignments": {
            "path": str(assignments),
            "sha256": sha256_file(assignments),
            "clusters": len(clusters),
        },
        "zero_sequence_cluster_overlap": True,
        "overlap_audit": {
            "train_clean__validation": {"sequence_cluster": 0},
            "train_clean__test": {"sequence_cluster": 0},
            "validation__test": {"sequence_cluster": 0},
        },
        "test_status": "sealed_inner_test_not_read_during_demo_selection",
        "historical_test_read": False,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({**manifest, "manifest_sha256": sha256_file(manifest_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
