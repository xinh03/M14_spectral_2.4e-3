"""仅从旧 train 序列簇派生 M7 inner split。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .data import sha256_file
from .m7_lifecycle import atomic_write_json


M7_SPLIT_SEED = 20260801


def assign_inner_partition(cluster_id: str, seed: int = M7_SPLIT_SEED) -> tuple[str, str, float]:
    digest = hashlib.sha256(f"m7|{seed}|{cluster_id}".encode("utf-8")).hexdigest()
    unit = int(digest, 16) / 2**256
    if unit < 0.10:
        partition = "inner_validation"
    elif unit < 0.20:
        partition = "inner_calibration"
    else:
        partition = "inner_train"
    return partition, digest, unit


def build_m7_inner_split(
    old_group_assignments_path: str | Path,
    output_directory: str | Path,
    *,
    seed: int = M7_SPLIT_SEED,
) -> dict[str, Any]:
    source = Path(old_group_assignments_path).resolve()
    table = pq.read_table(source, columns=["group_key", "partition", "row_count"])
    old_partitions = set(table["partition"].to_pylist())
    if not {"train", "validation", "test"} <= old_partitions:
        raise ValueError("旧 sequence split 缺少 train/validation/test")

    rows = []
    counts = {"inner_train": 0, "inner_calibration": 0, "inner_validation": 0}
    cluster_counts = {name: 0 for name in counts}
    for row in table.to_pylist():
        if row["partition"] != "train":
            continue
        partition, digest, unit = assign_inner_partition(str(row["group_key"]), seed)
        row_count = int(row["row_count"])
        rows.append({
            "sequence_cluster": str(row["group_key"]),
            "old_partition": "train",
            "inner_partition": partition,
            "assignment_sha256": digest,
            "assignment_unit_interval": unit,
            "old_row_count": row_count,
        })
        counts[partition] += row_count
        cluster_counts[partition] += 1
    if not rows or not all(cluster_counts.values()):
        raise RuntimeError(f"inner split 为空或缺少分区：{cluster_counts}")

    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    assignments_path = output / "group_assignments.parquet"
    pq.write_table(pa.Table.from_pylist(rows), assignments_path, compression="zstd")
    manifest = {
        "schema_version": "1.0.0",
        "split_id": "m7_inner_sequence_cluster",
        "derivation": "old_train_only_label_independent_sha256",
        "seed": seed,
        "formula": 'u=int(SHA256("m7|<seed>|"+cluster_id),16)/2^256',
        "thresholds": {"inner_validation": [0.0, 0.1], "inner_calibration": [0.1, 0.2], "inner_train": [0.2, 1.0]},
        "old_test_status": "retired_contaminated_for_m7",
        "input_group_assignments": str(source),
        "input_sha256": sha256_file(source),
        "cluster_counts": cluster_counts,
        "row_counts_from_old_manifest": counts,
        "assignments_path": str(assignments_path),
        "assignments_sha256": sha256_file(assignments_path),
        "zero_cluster_overlap": True,
    }
    manifest_path = output / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    return manifest

