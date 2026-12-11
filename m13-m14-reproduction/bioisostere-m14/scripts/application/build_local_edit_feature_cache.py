#!/usr/bin/env python3
"""在冻结 base cache 旁构建逐行局部替换特征；不读取任何标签列。"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.features import MolecularFeatureConfig
from scripts.application.train_activity_model import (
    PartitionResolver,
    _MoleculeFeatureProcessor,
    _atomic_torch_save,
    _tensor_payload_sha256,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 M6 局部 edit bit-packed 特征缓存")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--esm-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-bits", type=int, default=512)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--feature-workers", type=int, default=32)
    parser.add_argument("--scan-batch-rows", type=int, default=65_536)
    return parser.parse_args()


def select_rows(connection: sqlite3.Connection, smiles_values: list[str]) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    for start in range(0, len(smiles_values), 800):
        chunk = smiles_values[start : start + 800]
        placeholders = ",".join("?" for _ in chunk)
        for smiles, fingerprint in connection.execute(
            f"SELECT smiles, fingerprint FROM fingerprints WHERE smiles IN ({placeholders})",
            chunk,
        ):
            result[str(smiles)] = bytes(fingerprint)
    return result


def main() -> None:
    args = parse_args()
    if args.n_bits % 8:
        raise ValueError("n_bits 必须能被 8 整除")
    resolver = PartitionResolver(args.split_manifest)
    if resolver.split_id != "sequence_cluster_holdout":
        raise RuntimeError("当前局部 edit cache 仅绑定 sequence_cluster_holdout")
    base_manifest_path = args.base_cache / "manifest.json"
    base = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if base["dataset_sha256"] != sha256_file(args.dataset):
        raise RuntimeError("dataset 与 base cache 不一致")
    if base["split_manifest_sha256"] != resolver.sha256:
        raise RuntimeError("split 与 base cache 不一致")
    esm_manifest_path = args.esm_features.with_suffix(".manifest.json")
    esm_manifest = json.loads(esm_manifest_path.read_text(encoding="utf-8"))
    if esm_manifest["base_cache_manifest_sha256"] != sha256_file(base_manifest_path):
        raise RuntimeError("ESM 特征与 base cache 不一致")
    if esm_manifest["output_sha256"] != sha256_file(args.esm_features):
        raise RuntimeError("ESM 特征文件哈希漂移")
    if args.output_dir.exists():
        existing = args.output_dir / "manifest.json"
        if existing.is_file():
            print(existing.read_text(encoding="utf-8"))
            return
        raise RuntimeError("输出目录已存在但不完整")

    temporary = args.output_dir.parent / f".{args.output_dir.name}.building"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    db_path = temporary / "fingerprints.sqlite"
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        "CREATE TABLE fingerprints (smiles TEXT PRIMARY KEY, fingerprint BLOB NOT NULL) WITHOUT ROWID"
    )
    processor = _MoleculeFeatureProcessor(args.feature_workers)
    config = MolecularFeatureConfig(radius=args.radius, n_bits=args.n_bits, include_chirality=True)
    buffers = {
        partition: {key: [] for key in (
            "source_fragment_fingerprint", "destination_fragment_fingerprint",
            "context_fingerprint", "edit_scalar_features"
        )}
        for partition in ("train", "validation", "test")
    }
    shard_index = {partition: 0 for partition in buffers}
    records = {partition: [] for partition in buffers}
    rows_seen = {partition: 0 for partition in buffers}
    target_rows = {
        partition: [int(item["rows"]) for item in base["shards"][partition]]
        for partition in buffers
    }

    def flush(partition: str) -> None:
        buffer = buffers[partition]
        count = len(buffer["edit_scalar_features"])
        if not count:
            return
        expected = target_rows[partition][shard_index[partition]]
        if count != expected:
            raise RuntimeError(f"{partition} edit/base shard 行数不一致：{count}!={expected}")
        width = args.n_bits // 8
        payload = {
            key: torch.from_numpy(np.frombuffer(b"".join(buffer[key]), dtype=np.uint8).reshape(count, width).copy())
            for key in (
                "source_fragment_fingerprint", "destination_fragment_fingerprint", "context_fingerprint"
            )
        }
        payload["edit_scalar_features"] = torch.tensor(
            buffer["edit_scalar_features"], dtype=torch.float32
        )
        relative = Path(partition) / f"shard-{shard_index[partition]:06d}.pt"
        path = temporary / relative
        _atomic_torch_save(payload, path)
        records[partition].append({
            "path": str(relative), "rows": count, "sha256": sha256_file(path),
            "content_sha256": _tensor_payload_sha256(payload),
            "base_shard": base["shards"][partition][shard_index[partition]]["path"],
            "base_shard_sha256": base["shards"][partition][shard_index[partition]]["sha256"],
        })
        shard_index[partition] += 1
        buffers[partition] = {key: [] for key in buffer}

    columns = [
        "sequence_sha256", "source_fragment", "destination_fragment", "context_smiles",
        "cut_count", "variable_heavy_total",
    ]
    parquet = pq.ParquetFile(args.dataset)
    try:
        for arrow_batch in parquet.iter_batches(batch_size=args.scan_batch_rows, columns=columns):
            rows = arrow_batch.to_pylist()
            unique = list(dict.fromkeys(
                str(row[key])
                for row in rows
                for key in ("source_fragment", "destination_fragment", "context_smiles")
            ))
            existing = select_rows(connection, unique)
            missing = [(smiles, smiles) for smiles in unique if smiles not in existing]
            computed = processor.compute(missing, config)
            connection.executemany(
                "INSERT INTO fingerprints VALUES (?, ?)",
                [(smiles, fingerprint) for _, smiles, fingerprint, _ in computed],
            )
            connection.commit()
            existing.update({smiles: fingerprint for _, smiles, fingerprint, _ in computed})
            for row in rows:
                partition = resolver.partition(row)
                buffer = buffers[partition]
                buffer["source_fragment_fingerprint"].append(existing[str(row["source_fragment"])])
                buffer["destination_fragment_fingerprint"].append(existing[str(row["destination_fragment"])])
                buffer["context_fingerprint"].append(existing[str(row["context_smiles"])])
                buffer["edit_scalar_features"].append([
                    float(np.log1p(int(row["cut_count"]))),
                    float(np.log1p(int(row["variable_heavy_total"]))),
                ])
                rows_seen[partition] += 1
                expected = target_rows[partition][shard_index[partition]]
                if len(buffer["edit_scalar_features"]) == expected:
                    flush(partition)
        for partition in buffers:
            flush(partition)
            if shard_index[partition] != len(target_rows[partition]):
                raise RuntimeError(f"{partition} shard 数不一致")
            if rows_seen[partition] != int(base["partition_rows"][partition]):
                raise RuntimeError(f"{partition} 总行数不一致")
    finally:
        processor.close()
        connection.close()
    for suffix in ("", "-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)
    manifest = {
        "schema_version": "1.0.0",
        "method": "morgan_local_edit_context_plus_esm2",
        "dataset_sha256": sha256_file(args.dataset),
        "split_manifest_sha256": resolver.sha256,
        "base_cache": str(args.base_cache.resolve()),
        "base_cache_manifest_sha256": sha256_file(base_manifest_path),
        "esm_features": str(args.esm_features.resolve()),
        "esm_features_sha256": sha256_file(args.esm_features),
        "esm_manifest_sha256": sha256_file(esm_manifest_path),
        "edit_n_bits": args.n_bits,
        "edit_radius": args.radius,
        "partition_rows": rows_seen,
        "shards": records,
        "test_labels_read": False,
        "alignment_contract": "same_dataset_order_partition_filter_and_base_shard_row_boundaries",
    }
    (temporary / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    temporary.replace(args.output_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
