#!/usr/bin/env python3
"""从 M7 高质量证据单元构建嵌套支持集与固定评价集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


def id_stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for batch in pq.ParquetFile(path).iter_batches(columns=["evidence_id"], batch_size=100_000):
        for value in batch.column(0).to_pylist():
            digest.update(str(value).encode("utf-8") + b"\n")
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 M7 嵌套支持集")
    parser.add_argument("--evidence", type=Path, default=Path("data/processed/application/m7/quality_dataset/evidence_units.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/application/m7/support_sets"))
    parser.add_argument("--seed", type=int, default=20260801)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100_000, 300_000, 600_000])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.evidence.resolve()
    con = duckdb.connect()
    con.execute("SET threads=16")
    eligible = "quality_tier IN ('Tier1_internal','Tier2_local_not_Tier1') AND NOT strong_direction_conflict"
    sizes = sorted(set(args.sizes))
    artifacts = []
    previous_ids: set[str] | None = None
    try:
        available = con.execute(
            f"SELECT count(*) FROM read_parquet('{source}') WHERE inner_partition='inner_train' AND {eligible}"
        ).fetchone()[0]
        for size in sizes:
            actual = min(size, available)
            path = (args.output / f"S{size // 1000}k.parquet").resolve()
            con.execute(f"""
              COPY (
                SELECT * EXCLUDE(hash_score), row_number() OVER (ORDER BY hash_score,evidence_id) AS support_rank
                FROM (
                  SELECT *,sha256('m7-support|{args.seed}|'||evidence_id) AS hash_score
                  FROM read_parquet('{source}')
                  WHERE inner_partition='inner_train' AND {eligible}
                  ORDER BY hash_score,evidence_id LIMIT {actual}
                )
                ORDER BY support_rank
              ) TO '{path}' (FORMAT PARQUET,COMPRESSION ZSTD,ROW_GROUP_SIZE 50000)
            """)
            ids = set(pq.read_table(path, columns=["evidence_id"])["evidence_id"].to_pylist())
            nested = previous_ids is None or previous_ids <= ids
            if not nested or len(ids) != actual:
                raise RuntimeError(f"支持集不嵌套或 ID 不唯一：S{size}")
            previous_ids = ids
            artifacts.append({
                "requested_size": size, "actual_size": actual, "path": str(path),
                "sha256": sha256_file(path), "ordered_id_sha256": id_stream_sha256(path),
                "nested_with_previous": nested,
            })
        evaluations = []
        for partition in ("inner_calibration", "inner_validation"):
            path = (args.output / f"{partition}.parquet").resolve()
            con.execute(f"""
              COPY (
                SELECT * FROM read_parquet('{source}')
                WHERE inner_partition='{partition}' AND {eligible}
                ORDER BY evidence_id
              ) TO '{path}' (FORMAT PARQUET,COMPRESSION ZSTD,ROW_GROUP_SIZE 50000)
            """)
            count = pq.ParquetFile(path).metadata.num_rows
            evaluations.append({"partition": partition, "rows": count, "path": str(path),
                                "sha256": sha256_file(path), "ordered_id_sha256": id_stream_sha256(path)})
    finally:
        con.close()
    manifest = {
        "schema_version": "1.0.0", "created_utc": utc_now(), "seed": args.seed,
        "score_formula": "SHA256('m7-support|<seed>|'+evidence_id)",
        "source": str(source), "source_sha256": sha256_file(source),
        "eligibility": eligible, "eligible_inner_train": available,
        "classification_loss_mask": "NOT four_class_conflict",
        "support_sets": artifacts, "fixed_evaluation_sets": evaluations,
    }
    target = args.output / "manifest.json"
    atomic_write_json(target, manifest)
    print(json.dumps({**manifest, "manifest": str(target), "manifest_sha256": sha256_file(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
