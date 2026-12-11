#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.features import (
    MolecularFeatureConfig,
    ProteinFeatureConfig,
    endpoint_features,
    hashed_kmer_features,
    molecular_descriptors,
    morgan_fingerprint,
    molecule_to_pyg,
    pack_binary_fingerprint,
    tokenize_protein,
    unpack_binary_fingerprints,
)
from bioisostere_pipeline.modeling.models import build_model
from bioisostere_pipeline.modeling.training import TrainerConfig, train_model


REQUIRED_COLUMNS = (
    "model_row_id",
    "source_smiles",
    "destination_smiles",
    "protein_sequence",
    "delta_pactivity",
    "source_molecule_id",
    "destination_molecule_id",
    "source_scaffold",
    "destination_scaffold",
    "target_chembl_id",
    "context_smiles",
    "undirected_replacement",
    "sequence_sha256",
)

CACHE_SCHEMA_VERSION = "1.2.0"
CACHE_FEATURE_WORKER_CHUNKSIZE = 64


class PartitionResolver:
    """只消费冻结 manifest，不重新随机划分，也不接触标签。"""

    def __init__(self, manifest_path: Path, *, load_assignments: bool = True):
        self.path = manifest_path.resolve()
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "passed":
            raise RuntimeError(f"split manifest 未通过：{self.manifest.get('status')}")
        if not self.manifest.get("leakage_audit", {}).get("entity_zero_overlap"):
            raise RuntimeError("split manifest 缺少 entity_zero_overlap 门禁")
        self.split_id = str(self.manifest["split_id"])
        self.group_partition: dict[str, str] = {}
        self.entity_partition: dict[tuple[str, str], str] = {}
        self.sequence_clusters: dict[str, str] = {}
        self.assignments_loaded = False
        if load_assignments:
            self.load_assignments()

    def load_assignments(self) -> None:
        if self.assignments_loaded:
            return
        assignments = pq.read_table(self.manifest["group_assignments"]).to_pylist()
        self.group_partition = {
            str(row["group_key"]): str(row["partition"]) for row in assignments
        }
        entity_path = self.manifest.get("entity_to_group")
        if entity_path:
            for row in pq.read_table(entity_path).to_pylist():
                self.entity_partition[(str(row["entity_type"]), str(row["entity_key"]))] = str(
                    row["partition"]
                )
        sequence_path = self.manifest.get("sequence_clusters")
        self.sequence_clusters = {
            str(row["sequence_sha256"]): str(row["sequence_cluster"])
            for row in pq.read_table(sequence_path).to_pylist()
        }
        self.assignments_loaded = True

    @property
    def sha256(self) -> str:
        return sha256_file(self.path)

    def partition(self, row: Mapping[str, Any]) -> str:
        if not self.assignments_loaded:
            raise RuntimeError("当前 PartitionResolver 是轻量模式，需先 load_assignments()")
        split = self.split_id
        if split == "target_holdout":
            return self.group_partition[str(row["target_chembl_id"])]
        if split == "context_holdout":
            return self.group_partition[str(row["context_smiles"])]
        if split == "replacement_cold":
            return self.group_partition[str(row["undirected_replacement"])]
        if split == "sequence_cluster_holdout":
            cluster = self.sequence_clusters[str(row["sequence_sha256"])]
            return self.group_partition[cluster]
        if split == "compound_disjoint":
            return self.entity_partition[("molecule_id", str(row["source_molecule_id"]))]
        if split == "scaffold_disjoint":
            return self.entity_partition[("scaffold", str(row["source_scaffold"]))]
        if split == "double_cold_sequence_scaffold":
            cluster = self.sequence_clusters[str(row["sequence_sha256"])]
            return self.entity_partition[("sequence_cluster", cluster)]
        if split == "double_cold_target_replacement":
            return self.entity_partition[("target_chembl_id", str(row["target_chembl_id"]))]
        raise ValueError(f"不支持的 split：{split}")


class PartitionFeatureDataset(IterableDataset):
    def __init__(
        self,
        dataset_path: Path,
        resolver: PartitionResolver,
        partition: str,
        architecture: str,
        molecule_config: MolecularFeatureConfig,
        protein_config: ProteinFeatureConfig,
        batch_rows: int = 8192,
    ):
        super().__init__()
        self.dataset_path = dataset_path
        self.resolver = resolver
        self.partition_name = partition
        self.architecture = architecture
        self.molecule_config = molecule_config
        self.protein_config = protein_config
        self.batch_rows = batch_rows

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        shard_id = rank * worker_count + worker_id
        shard_count = world_size * worker_count
        selected_index = 0
        parquet = pq.ParquetFile(self.dataset_path)
        for batch in parquet.iter_batches(batch_size=self.batch_rows, columns=REQUIRED_COLUMNS):
            for row in batch.to_pylist():
                if self.resolver.partition(row) != self.partition_name:
                    continue
                if selected_index % shard_count != shard_id:
                    selected_index += 1
                    continue
                selected_index += 1
                sequence = str(row["protein_sequence"])
                tokens, mask, _ = tokenize_protein(
                    sequence, max_tokens=self.protein_config.max_tokens
                )
                item: dict[str, Any] = {
                    "protein_tokens": torch.from_numpy(tokens),
                    "protein_mask": torch.from_numpy(mask),
                    "delta": torch.tensor(float(row["delta_pactivity"]), dtype=torch.float32),
                    "class_label": torch.tensor(
                        0
                        if float(row["delta_pactivity"]) < -1.0
                        else 2
                        if float(row["delta_pactivity"]) > 1.0
                        else 1,
                        dtype=torch.int8,
                    ),
                }
                if self.architecture == "m3_molecular_gnn_protein_cnn":
                    item["source_graph"] = molecule_to_pyg(str(row["source_smiles"]))
                    item["destination_graph"] = molecule_to_pyg(str(row["destination_smiles"]))
                else:
                    item["source_features"] = torch.from_numpy(
                        endpoint_features(str(row["source_smiles"]), self.molecule_config)
                    )
                    item["destination_features"] = torch.from_numpy(
                        endpoint_features(str(row["destination_smiles"]), self.molecule_config)
                    )
                if self.architecture in {
                    "b2_fingerprint_protein_kmer",
                    "m1_dual_tower_mlp",
                }:
                    item["protein_features"] = torch.from_numpy(
                        hashed_kmer_features(
                            sequence,
                            kmer_sizes=self.protein_config.kmer_sizes,
                            dimension=self.protein_config.hashed_dimension,
                        )
                    )
                yield item


def feature_cache_key(
    *,
    dataset_sha256: str,
    split_manifest_sha256: str,
    molecule_config: MolecularFeatureConfig,
    protein_config: ProteinFeatureConfig,
) -> str:
    contract = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "dataset_sha256": dataset_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "molecule_config": molecule_config.__dict__,
        "protein_config": protein_config.__dict__,
    }
    return canonical_hash(contract)[:24]


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(dict(payload), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _tensor_payload_sha256(payload: Mapping[str, Tensor]) -> str:
    """与 torch 容器元数据/临时文件名无关的确定性 tensor 内容哈希。"""
    digest = hashlib.sha256()
    for key in sorted(payload):
        tensor = payload[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _database_rows(connection: sqlite3.Connection, molecule_ids: list[str]) -> dict[str, tuple[str, bytes, bytes]]:
    result: dict[str, tuple[str, bytes, bytes]] = {}
    for start in range(0, len(molecule_ids), 800):
        chunk = molecule_ids[start : start + 800]
        placeholders = ",".join("?" for _ in chunk)
        for key, smiles, fingerprint, descriptors in connection.execute(
            f"SELECT molecule_key, smiles, fingerprint, descriptors "
            f"FROM molecule_features WHERE molecule_key IN ({placeholders})",
            chunk,
        ):
            result[str(key)] = (str(smiles), bytes(fingerprint), bytes(descriptors))
    return result


def _compute_molecule_feature_task(
    task: tuple[str, str, int, int, bool],
) -> tuple[str, str, bytes, bytes]:
    """ProcessPool 顶层纯函数；不读 split/标签，不写共享状态。"""
    molecule_key, smiles, radius, n_bits, include_chirality = task
    fingerprint = pack_binary_fingerprint(
        morgan_fingerprint(
            smiles,
            radius=radius,
            n_bits=n_bits,
            include_chirality=include_chirality,
        )
    ).tobytes()
    descriptors = molecular_descriptors(smiles).astype(np.float32, copy=False).tobytes()
    return molecule_key, smiles, fingerprint, descriptors


class _MoleculeFeatureProcessor:
    """跨 Arrow batch 复用的、保序且异常可收敛的 RDKit 进程池。"""

    def __init__(self, workers: int, *, chunksize: int = CACHE_FEATURE_WORKER_CHUNKSIZE):
        if workers <= 0:
            raise ValueError("cache feature workers 必须为正整数")
        if chunksize <= 0:
            raise ValueError("cache feature chunksize 必须为正整数")
        self.workers = workers
        self.chunksize = chunksize
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None

    def compute(
        self,
        molecules: list[tuple[str, str]],
        config: MolecularFeatureConfig,
    ) -> list[tuple[str, str, bytes, bytes]]:
        tasks = [
            (key, smiles, config.radius, config.n_bits, config.include_chirality)
            for key, smiles in molecules
        ]
        if not tasks:
            return []
        if self.workers == 1:
            return [_compute_molecule_feature_task(task) for task in tasks]
        if self._executor is None:
            self._executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        # executor.map 保留 tasks 的输入顺序；因此 worker 完成先后不会改变
        # SQLite 插入顺序、pair shard 行序或任何特征值。
        return list(
            self._executor.map(
                _compute_molecule_feature_task,
                tasks,
                chunksize=self.chunksize,
            )
        )

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


def _build_feature_cache_impl(
    dataset_path: Path,
    resolver: PartitionResolver,
    cache_directory: Path,
    molecule_config: MolecularFeatureConfig,
    protein_config: ProteinFeatureConfig,
    feature_processor: _MoleculeFeatureProcessor,
    *,
    shard_rows: int = 65_536,
    scan_batch_rows: int = 65_536,
) -> dict[str, Any]:
    """一次扫描构建 split 固化、bit-packed、可按 rank 零重复读取的缓存。"""
    if cache_directory.exists():
        manifest_path = cache_directory / "manifest.json"
        if manifest_path.exists():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = {
                "dataset_sha256": resolver.manifest["input_sha256"],
                "split_manifest_sha256": resolver.sha256,
                "molecule_config": json.loads(json.dumps(molecule_config.__dict__)),
                "protein_config": json.loads(json.dumps(protein_config.__dict__)),
            }
            for field, value in expected.items():
                if existing_manifest.get(field) != value:
                    raise RuntimeError(f"已存在的缓存与当前任务不兼容：{field}")
            return existing_manifest
        raise RuntimeError(f"缓存目录已存在但不完整，拒绝覆盖：{cache_directory}")
    cache_directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_directory.parent / f".{cache_directory.name}.building-{os.getpid()}"
    if temporary.exists():
        raise RuntimeError(f"临时缓存目录冲突：{temporary}")
    temporary.mkdir(parents=True)
    molecule_database = temporary / "molecules.sqlite"
    connection = sqlite3.connect(molecule_database)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        """
        CREATE TABLE molecule_features (
            molecule_key TEXT PRIMARY KEY,
            smiles TEXT NOT NULL,
            fingerprint BLOB NOT NULL,
            descriptors BLOB NOT NULL
        ) WITHOUT ROWID
        """
    )
    packed_width = molecule_config.n_bits // 8
    if molecule_config.n_bits % 8:
        raise ValueError("缓存要求 Morgan n_bits 能被 8 整除")
    buffer_keys = (
        "source_fingerprint",
        "destination_fingerprint",
        "source_descriptors",
        "destination_descriptors",
        "protein_index",
        "delta",
        "class_label",
    )
    buffers: dict[str, dict[str, list[Any]]] = {
        partition: {key: [] for key in buffer_keys}
        for partition in ("train", "validation", "test")
    }
    shard_index = {partition: 0 for partition in buffers}
    shard_records: dict[str, list[dict[str, Any]]] = {partition: [] for partition in buffers}
    partition_rows = {partition: 0 for partition in buffers}
    class_counts = {partition: [0, 0, 0] for partition in buffers}
    protein_indices: dict[str, int] = {}
    protein_sequences: dict[str, str] = {}
    protein_kmers: list[np.ndarray] = []
    protein_tokens: list[np.ndarray] = []
    protein_lengths: list[int] = []
    generated_molecule_count = 0
    build_started = time.perf_counter()

    def flush(partition: str) -> None:
        buffer = buffers[partition]
        count = len(buffer["delta"])
        if not count:
            return
        path = temporary / partition / f"shard-{shard_index[partition]:06d}.pt"
        payload = {
            "source_fingerprint": torch.from_numpy(
                np.frombuffer(b"".join(buffer["source_fingerprint"]), dtype=np.uint8)
                .reshape(count, packed_width)
                .copy()
            ),
            "destination_fingerprint": torch.from_numpy(
                np.frombuffer(b"".join(buffer["destination_fingerprint"]), dtype=np.uint8)
                .reshape(count, packed_width)
                .copy()
            ),
            "source_descriptors": torch.from_numpy(
                np.frombuffer(b"".join(buffer["source_descriptors"]), dtype=np.float32)
                .reshape(count, 8)
                .copy()
            ),
            "destination_descriptors": torch.from_numpy(
                np.frombuffer(b"".join(buffer["destination_descriptors"]), dtype=np.float32)
                .reshape(count, 8)
                .copy()
            ),
            "protein_index": torch.tensor(buffer["protein_index"], dtype=torch.int32),
            "delta": torch.tensor(buffer["delta"], dtype=torch.float32),
            "class_label": torch.tensor(buffer["class_label"], dtype=torch.int8),
        }
        _atomic_torch_save(payload, path)
        shard_records[partition].append(
            {
                "path": str(path.relative_to(temporary)),
                "rows": count,
                "sha256": sha256_file(path),
                "content_sha256": _tensor_payload_sha256(payload),
            }
        )
        shard_index[partition] += 1
        buffers[partition] = {key: [] for key in buffer_keys}

    parquet = pq.ParquetFile(dataset_path)
    for arrow_batch in parquet.iter_batches(batch_size=scan_batch_rows, columns=REQUIRED_COLUMNS):
        rows = arrow_batch.to_pylist()
        molecule_smiles: dict[str, str] = {}
        for row in rows:
            for prefix in ("source", "destination"):
                molecule_key = str(row[f"{prefix}_molecule_id"])
                smiles = str(row[f"{prefix}_smiles"])
                previous = molecule_smiles.setdefault(molecule_key, smiles)
                if previous != smiles:
                    raise RuntimeError(f"同一 molecule ID 对应不同 SMILES：{molecule_key}")
        existing = _database_rows(connection, list(molecule_smiles))
        missing_molecules: list[tuple[str, str]] = []
        for molecule_key, smiles in molecule_smiles.items():
            if molecule_key in existing:
                if existing[molecule_key][0] != smiles:
                    raise RuntimeError(f"跨 batch 的 molecule ID/SMILES 冲突：{molecule_key}")
                continue
            missing_molecules.append((molecule_key, smiles))
        missing_rows = feature_processor.compute(missing_molecules, molecule_config)
        generated_molecule_count += len(missing_rows)
        for molecule_key, smiles, fingerprint, descriptors in missing_rows:
            existing[molecule_key] = (smiles, fingerprint, descriptors)
        connection.executemany(
            "INSERT INTO molecule_features VALUES (?, ?, ?, ?)", missing_rows
        )
        connection.commit()
        # Retrieve entries that existed in previous batches but were not in the
        # first query result due to newly computed rows being merged above.
        if len(existing) != len(molecule_smiles):
            existing = _database_rows(connection, list(molecule_smiles))
        for row in rows:
            partition = resolver.partition(row)
            sequence_hash = str(row["sequence_sha256"])
            sequence = str(row["protein_sequence"])
            if sequence_hash not in protein_indices:
                protein_indices[sequence_hash] = len(protein_indices)
                protein_sequences[sequence_hash] = sequence
                protein_kmers.append(
                    hashed_kmer_features(
                        sequence,
                        kmer_sizes=protein_config.kmer_sizes,
                        dimension=protein_config.hashed_dimension,
                    ).astype(np.float16)
                )
                tokens, mask, _ = tokenize_protein(sequence, max_tokens=protein_config.max_tokens)
                protein_tokens.append(tokens.astype(np.uint8))
                protein_lengths.append(int(mask.sum()))
            elif protein_sequences[sequence_hash] != sequence:
                raise RuntimeError("同一 sequence_sha256 对应不同蛋白序列")
            source = existing[str(row["source_molecule_id"])]
            destination = existing[str(row["destination_molecule_id"])]
            buffer = buffers[partition]
            buffer["source_fingerprint"].append(source[1])
            buffer["destination_fingerprint"].append(destination[1])
            buffer["source_descriptors"].append(source[2])
            buffer["destination_descriptors"].append(destination[2])
            buffer["protein_index"].append(protein_indices[sequence_hash])
            delta = float(row["delta_pactivity"])
            buffer["delta"].append(delta)
            class_label = 0 if delta < -1.0 else 2 if delta > 1.0 else 1
            buffer["class_label"].append(class_label)
            partition_rows[partition] += 1
            class_counts[partition][class_label] += 1
            if len(buffer["delta"]) >= shard_rows:
                flush(partition)
    for partition in buffers:
        flush(partition)
    connection.close()
    for suffix in ("", "-wal", "-shm"):
        (Path(str(molecule_database) + suffix)).unlink(missing_ok=True)
    protein_path = temporary / "proteins.pt"
    protein_payload = {
        "kmer": torch.from_numpy(np.stack(protein_kmers)),
        "tokens": torch.from_numpy(np.stack(protein_tokens)),
        "length": torch.tensor(protein_lengths, dtype=torch.int32),
    }
    _atomic_torch_save(protein_payload, protein_path)
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": resolver.manifest["input_sha256"],
        "split_id": resolver.split_id,
        "split_manifest_path": str(resolver.path),
        "split_manifest_sha256": resolver.sha256,
        "molecule_config": molecule_config.__dict__,
        "protein_config": protein_config.__dict__,
        "partition_rows": partition_rows,
        "class_counts": class_counts,
        "shards": shard_records,
        "protein_count": len(protein_indices),
        "protein_sequence_sha256_by_index": [
            key for key, _ in sorted(protein_indices.items(), key=lambda item: item[1])
        ],
        "protein_features": {
            "path": "proteins.pt",
            "sha256": sha256_file(protein_path),
            "content_sha256": _tensor_payload_sha256(protein_payload),
            "kmer_storage_dtype": "float16",
            "token_storage_dtype": "uint8",
        },
        "direction_definition": "destination_pactivity - source_pactivity",
        "activity_class_threshold": 1.0,
        "cache_contains_labels_for_all_partitions": True,
        "test_labels_used_by_train_or_validation_loader": False,
        "feature_generation_contract": {
            "worker_function": "rdkit_morgan_and_eight_2d_descriptors_v1",
            "unique_key": "source_or_destination_molecule_id_with_smiles_conflict_gate",
            "executor_map_preserves_input_order": True,
            "sqlite_and_shard_writes_main_process_only": True,
            "features_independent_of_worker_count": True,
        },
        "feature_generation_execution": {
            "workers": feature_processor.workers,
            "executor": "inline" if feature_processor.workers == 1 else "persistent_process_pool",
            "multiprocessing_start_method": "none"
            if feature_processor.workers == 1
            else "spawn",
            "chunksize": feature_processor.chunksize,
        },
    }
    elapsed_seconds = time.perf_counter() - build_started
    manifest["build_observations"] = {
        "elapsed_seconds": round(elapsed_seconds, 6),
        "rows_per_second": round(sum(partition_rows.values()) / max(elapsed_seconds, 1e-9), 3),
        "unique_molecules_generated": generated_molecule_count,
        "unique_molecules_per_second": round(
            generated_molecule_count / max(elapsed_seconds, 1e-9), 3
        ),
    }
    # Worker count and wall-clock throughput describe execution, not feature
    # identity. Excluding them keeps the contract hash identical for 1/64 workers.
    contract_payload = {
        key: value
        for key, value in manifest.items()
        if key not in {
            "feature_generation_execution",
            "build_observations",
            "shards",
            "protein_features",
        }
    }
    contract_payload["shards"] = {
        partition: [
            {
                "path": shard["path"],
                "rows": shard["rows"],
                "content_sha256": shard["content_sha256"],
            }
            for shard in shards
        ]
        for partition, shards in manifest["shards"].items()
    }
    contract_payload["protein_features"] = {
        key: value for key, value in manifest["protein_features"].items() if key != "sha256"
    }
    manifest["cache_contract_sha256"] = canonical_hash(contract_payload)
    (temporary / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(cache_directory)
    return manifest


def build_feature_cache(
    dataset_path: Path,
    resolver: PartitionResolver,
    cache_directory: Path,
    molecule_config: MolecularFeatureConfig,
    protein_config: ProteinFeatureConfig,
    *,
    shard_rows: int = 65_536,
    scan_batch_rows: int = 65_536,
    feature_workers: int = 1,
) -> dict[str, Any]:
    """异常安全包装：关闭进程池并删除本次未提交的临时目录。"""
    temporary = cache_directory.parent / f".{cache_directory.name}.building-{os.getpid()}"
    processor = _MoleculeFeatureProcessor(feature_workers)
    try:
        return _build_feature_cache_impl(
            dataset_path,
            resolver,
            cache_directory,
            molecule_config,
            protein_config,
            processor,
            shard_rows=shard_rows,
            scan_batch_rows=scan_batch_rows,
        )
    except BaseException:
        # 目标 cache 只有在 manifest、protein table 和全部 shard 完成后才由
        # atomic directory rename 出现；失败只能清理显式的本次 PID 临时目录。
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    finally:
        processor.close()


class CachedBatchIterableDataset(IterableDataset):
    """直接产出预批次，并将每个 batch 唯一分配给一个 rank/worker。"""

    def __init__(
        self,
        cache_directory: Path,
        partition: str,
        architecture: str,
        *,
        batch_size: int,
        seed: int,
        equalize_ddp_steps: bool,
        verify_integrity: bool = False,
        edit_cache_directory: Path | None = None,
    ):
        super().__init__()
        self.cache_directory = cache_directory
        self.manifest = json.loads(
            (cache_directory / "manifest.json").read_text(encoding="utf-8")
        )
        self.partition = partition
        self.architecture = architecture
        self.batch_size = batch_size
        self.seed = seed
        self.equalize_ddp_steps = equalize_ddp_steps
        self.verify_integrity = bool(verify_integrity)
        self.edit_cache_directory = edit_cache_directory
        self.edit_manifest: dict[str, Any] | None = None
        if edit_cache_directory is not None:
            self.edit_manifest = json.loads(
                (edit_cache_directory / "manifest.json").read_text(encoding="utf-8")
            )
            if self.edit_manifest.get("base_cache_manifest_sha256") != sha256_file(
                cache_directory / "manifest.json"
            ):
                raise RuntimeError("局部 edit cache 与 base cache 不一致")
        self.epoch = 0
        if architecture == "m3_molecular_gnn_protein_cnn":
            raise ValueError("当前 bit-packed 缓存用于 B2/M1/M2；M3 图缓存尚未实现")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def assignment_audit(self, world_size: int) -> dict[str, Any]:
        total_batches = len(self._descriptors())
        used_batches = (
            total_batches - total_batches % world_size
            if self.equalize_ddp_steps and world_size > 1
            else total_batches
        )
        return {
            "partition": self.partition,
            "total_cached_rows": int(self.manifest["partition_rows"][self.partition]),
            "total_batches_before_equalization": total_batches,
            "batches_used_per_epoch": used_batches,
            "batches_per_rank": used_batches // world_size if world_size else 0,
            "dropped_batches_for_equal_steps": total_batches - used_batches,
            "maximum_dropped_rows_per_epoch": (total_batches - used_batches) * self.batch_size,
            "cross_rank_batch_overlap": 0,
            "assignment": "global_batch_index_mod_world_size_then_rank_batch_index_mod_worker_count",
        }

    def _descriptors(self) -> list[tuple[dict[str, Any], int, int]]:
        shards = list(self.manifest["shards"][self.partition])
        random.Random(self.seed + self.epoch).shuffle(shards)
        descriptors: list[tuple[dict[str, Any], int, int]] = []
        for shard in shards:
            starts = list(range(0, int(shard["rows"]), self.batch_size))
            for start in starts:
                descriptors.append((shard, start, min(start + self.batch_size, int(shard["rows"]))))
        return descriptors

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        descriptors = self._descriptors()
        if self.equalize_ddp_steps and world_size > 1:
            descriptors = descriptors[: len(descriptors) - len(descriptors) % world_size]
        cache_root = self.cache_directory.resolve()

        def frozen_payload_path(relative_path: str) -> Path:
            candidate = (cache_root / relative_path).resolve()
            try:
                candidate.relative_to(cache_root)
            except ValueError as exc:
                raise RuntimeError(f"cache manifest payload 路径越界：{relative_path}") from exc
            return candidate

        protein_record = self.manifest["protein_features"]
        protein_path = frozen_payload_path(str(protein_record["path"]))
        if self.verify_integrity and sha256_file(protein_path) != protein_record.get("sha256"):
            raise RuntimeError("protein feature 文件哈希与冻结 cache manifest 不一致")
        proteins = torch.load(
            str(protein_path),
            map_location="cpu",
            mmap=not self.verify_integrity,
            weights_only=True,
        )
        if self.verify_integrity and _tensor_payload_sha256(proteins) != protein_record.get(
            "content_sha256"
        ):
            raise RuntimeError("protein feature 内存快照内容哈希与冻结 cache manifest 不一致")
        edit_records_by_base: dict[str, Mapping[str, Any]] = {}
        edit_proteins: Mapping[str, Tensor] | None = None
        if self.architecture == "m6_local_edit_pretrained_protein_fusion":
            if self.edit_manifest is None or self.edit_cache_directory is None:
                raise RuntimeError("M6 必须提供冻结局部 edit cache")
            edit_records_by_base = {
                str(record["base_shard"]): record
                for record in self.edit_manifest["shards"][self.partition]
            }
            esm_path = Path(self.edit_manifest["esm_features"])
            if sha256_file(esm_path) != self.edit_manifest["esm_features_sha256"]:
                raise RuntimeError("ESM 蛋白特征哈希漂移")
            edit_proteins = torch.load(esm_path, map_location="cpu", weights_only=True)
        n_bits = int(self.manifest["molecule_config"]["n_bits"])
        current_path: Path | None = None
        current: Mapping[str, Tensor] | None = None
        current_permutation: Tensor | None = None
        current_edit: Mapping[str, Tensor] | None = None
        for global_batch_index, (shard, start, end) in enumerate(descriptors):
            if global_batch_index % world_size != rank:
                continue
            rank_batch_index = global_batch_index // world_size
            if rank_batch_index % worker_count != worker_id:
                continue
            path = frozen_payload_path(str(shard["path"]))
            if path != current_path:
                if self.verify_integrity and sha256_file(path) != shard.get("sha256"):
                    raise RuntimeError(f"cache shard 哈希与冻结 manifest 不一致：{path}")
                current = torch.load(
                    str(path),
                    map_location="cpu",
                    mmap=not self.verify_integrity,
                    weights_only=True,
                )
                if self.verify_integrity and _tensor_payload_sha256(current) != shard.get(
                    "content_sha256"
                ):
                    raise RuntimeError(
                        f"cache shard 内存快照内容哈希与冻结 manifest 不一致：{path}"
                    )
                current_path = path
                if self.architecture == "m6_local_edit_pretrained_protein_fusion":
                    edit_record = edit_records_by_base.get(str(shard["path"]))
                    if edit_record is None or self.edit_cache_directory is None:
                        raise RuntimeError(f"局部 edit cache 缺少 base shard：{shard['path']}")
                    edit_path = (self.edit_cache_directory / str(edit_record["path"])).resolve()
                    if self.verify_integrity and sha256_file(edit_path) != edit_record.get("sha256"):
                        raise RuntimeError(f"edit shard 哈希不一致：{edit_path}")
                    current_edit = torch.load(
                        str(edit_path),
                        map_location="cpu",
                        mmap=not self.verify_integrity,
                        weights_only=True,
                    )
                    if int(current_edit["edit_scalar_features"].shape[0]) != int(shard["rows"]):
                        raise RuntimeError("edit/base shard 行数不一致")
                generator = torch.Generator().manual_seed(
                    int.from_bytes(
                        hashlib.blake2b(
                            f"{self.seed}:{self.epoch}:{shard['path']}".encode(), digest_size=8
                        ).digest(),
                        "little",
                    )
                )
                current_permutation = torch.randperm(int(shard["rows"]), generator=generator)
            assert current is not None
            assert current_permutation is not None
            indices = current_permutation[start:end]
            source = torch.cat(
                [
                    unpack_binary_fingerprints(current["source_fingerprint"][indices], n_bits),
                    current["source_descriptors"][indices],
                ],
                dim=-1,
            )
            destination = torch.cat(
                [
                    unpack_binary_fingerprints(
                        current["destination_fingerprint"][indices], n_bits
                    ),
                    current["destination_descriptors"][indices],
                ],
                dim=-1,
            )
            protein_index = current["protein_index"][indices].long()
            batch: dict[str, Tensor] = {
                "source_features": source,
                "destination_features": destination,
                # 评估链路用它回连 cache manifest 中冻结的 sequence SHA256；
                # 模型 forward 会忽略该审计字段。
                "protein_index": protein_index,
                "delta": current["delta"][indices],
            }
            if "class_label" in current:
                batch["class_label"] = current["class_label"][indices].long()
            if self.architecture in {
                "b2_fingerprint_protein_kmer",
                "m1_dual_tower_mlp",
            }:
                batch["protein_features"] = proteins["kmer"][protein_index].float()
            elif self.architecture != "m6_local_edit_pretrained_protein_fusion":
                tokens = proteins["tokens"][protein_index].long()
                lengths = proteins["length"][protein_index].long()
                positions = torch.arange(tokens.shape[1]).unsqueeze(0)
                batch["protein_tokens"] = tokens
                batch["protein_mask"] = positions < lengths.unsqueeze(1)
            if self.architecture == "m6_local_edit_pretrained_protein_fusion":
                assert current_edit is not None and edit_proteins is not None
                assert self.edit_manifest is not None
                edit_n_bits = int(self.edit_manifest["edit_n_bits"])
                batch["source_fragment_features"] = unpack_binary_fingerprints(
                    current_edit["source_fragment_fingerprint"][indices], edit_n_bits
                )
                batch["destination_fragment_features"] = unpack_binary_fingerprints(
                    current_edit["destination_fragment_fingerprint"][indices], edit_n_bits
                )
                batch["context_features"] = unpack_binary_fingerprints(
                    current_edit["context_fingerprint"][indices], edit_n_bits
                )
                batch["edit_scalar_features"] = current_edit["edit_scalar_features"][indices]
                batch["protein_pretrained_features"] = edit_proteins["features"][
                    protein_index
                ].float()
            yield batch


def graph_collate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from torch_geometric.data import Batch

    return {
        "source_graph": Batch.from_data_list([row["source_graph"] for row in rows]),
        "destination_graph": Batch.from_data_list([row["destination_graph"] for row in rows]),
        "protein_tokens": torch.stack([row["protein_tokens"] for row in rows]),
        "protein_mask": torch.stack([row["protein_mask"] for row in rows]),
        "delta": torch.stack([row["delta"] for row in rows]),
        "class_label": torch.stack([row["class_label"] for row in rows]).long(),
    }


def count_training_classes(dataset_path: Path, resolver: PartitionResolver) -> list[int]:
    counts = [0, 0, 0]
    parquet = pq.ParquetFile(dataset_path)
    columns = list(REQUIRED_COLUMNS)
    for batch in parquet.iter_batches(batch_size=65_536, columns=columns):
        for row in batch.to_pylist():
            if resolver.partition(row) != "train":
                continue
            delta = float(row["delta_pactivity"])
            counts[0 if delta < -1.0 else 2 if delta > 1.0 else 1] += 1
    return counts


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="联合蛋白序列—分子对活性变化模型训练")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/application/modeling.json")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--architecture", default="b2_fingerprint_protein_kmer")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--regression-loss-weight", type=float, default=1.0)
    parser.add_argument("--classification-loss-weight", type=float, default=1.0)
    parser.add_argument("--reverse-loss-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument(
        "--protein-kernels",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        default=(3, 5, 7),
        help="蛋白 CNN kernel，以逗号分隔，例如 3,5,7",
    )
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--gradient-accumulation", type=int)
    parser.add_argument(
        "--feature-cache",
        type=Path,
        help="bit-packed 特征缓存目录；省略时按配置和输入哈希自动生成",
    )
    parser.add_argument(
        "--edit-feature-cache",
        type=Path,
        help="M6 的 fragment/context 与 ESM-2 并行缓存目录",
    )
    parser.add_argument("--cache-shard-rows", type=int, default=65_536)
    parser.add_argument(
        "--cache-feature-workers",
        type=int,
        default=min(64, max(1, (os.cpu_count() or 1) // 2)),
        help="缓存构建时持久 RDKit 进程池大小；默认不超过 64 个进程",
    )
    parser.add_argument(
        "--build-cache-only",
        action="store_true",
        help="单协调进程构建缓存后退出，可内部并行 RDKit；不要用 torchrun 启动",
    )
    parser.add_argument(
        "--raw-feature-fallback",
        action="store_true",
        help="逐 epoch 运行 RDKit，仅限小 fixture/M3；全量 B2/M1/M2 不推荐",
    )
    parser.add_argument(
        "--allow-device-fallback",
        action="store_true",
        help="仅用于 CPU/单卡冒烟测试；正式运行必须使用配置声明的 CUDA 6,7 DDP",
    )
    parser.add_argument("--check", action="store_true", help="只审计配置、split 和设备，不启动训练")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(config["training"]["data_loader"]["num_workers_per_rank"])
    )
    # 缓存训练只需 manifest/hash，不应让每个 DDP rank 都复制百万级
    # group/entity Python 字典。只有缓存构建或 raw fallback 才延迟加载。
    resolver = PartitionResolver(args.split_manifest, load_assignments=False)
    dataset_path = Path(resolver.manifest["input_path"])
    if not dataset_path.exists():
        raise FileNotFoundError(f"split manifest 对应数据集不存在：{dataset_path}")
    if sha256_file(dataset_path) != resolver.manifest["input_sha256"]:
        raise RuntimeError("数据集 SHA256 与 split manifest 不一致，拒绝训练")
    molecule_cfg = MolecularFeatureConfig(
        radius=int(config["features"]["molecule_pair"]["fingerprint"]["radius"]),
        n_bits=int(config["features"]["molecule_pair"]["fingerprint"]["n_bits"]),
        include_chirality=bool(
            config["features"]["molecule_pair"]["fingerprint"]["include_chirality"]
        ),
    )
    protein_cfg = ProteinFeatureConfig(
        kmer_sizes=tuple(config["features"]["protein"]["kmer_sizes"]),
        hashed_dimension=int(config["features"]["protein"]["hashed_kmer_dimension"]),
        max_tokens=int(config["features"]["protein"]["max_tokens"]),
    )
    run_seed = args.seed if args.seed is not None else int(config["training"]["seed_list"][0])
    cache_key = feature_cache_key(
        dataset_sha256=resolver.manifest["input_sha256"],
        split_manifest_sha256=resolver.sha256,
        molecule_config=molecule_cfg,
        protein_config=protein_cfg,
    )
    cache_directory = args.feature_cache or (
        PROJECT_ROOT / config["paths"]["feature_cache_root"] / resolver.split_id / cache_key
    )
    available = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    requested_devices = ",".join(
        str(value) for value in config["distributed"]["requested_physical_cuda_devices"]
    )
    world_size_audit = int(os.environ.get("WORLD_SIZE", "1"))
    workers_audit = max(1, num_workers)
    input_rows = int(resolver.manifest.get("input_rows", 0))
    bytes_per_cached_pair = 2 * (molecule_cfg.n_bits // 8) + 2 * 8 * 4 + 4 + 4
    audit = {
        "split_id": resolver.split_id,
        "split_manifest_sha256": resolver.sha256,
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": resolver.manifest["input_sha256"],
        "architecture": args.architecture,
        "feature_cache": str(cache_directory.resolve()),
        "feature_cache_exists": (cache_directory / "manifest.json").exists(),
        "cache_feature_workers": args.cache_feature_workers,
        "visible_cuda_devices": available,
        "requested_physical_cuda_devices": requested_devices,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "world_size": world_size_audit,
        "throughput_audit": {
            "raw_mode_full_parquet_scans_per_epoch_train_plus_validation": 2
            * world_size_audit
            * workers_audit,
            "raw_mode_recomputes_rdkit_each_epoch": True,
            "cache_mode_full_parquet_scans_per_epoch": 0,
            "cache_mode_rdkit_calls_per_epoch": 0,
            "cache_pair_bytes_before_container_overhead": bytes_per_cached_pair,
            "estimated_pair_cache_gib_before_container_overhead": round(
                input_rows * bytes_per_cached_pair / (1024**3), 3
            )
            if input_rows
            else None,
            "protein_features_stored_once_per_unique_sequence": True,
            "cache_batches_assigned_once_across_ranks": True,
        },
        "test_partition_used_for_training_or_selection": False,
    }
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.check:
        return
    if args.build_cache_only:
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("缓存只允许一个协调进程；RDKit 并行请用 --cache-feature-workers")
        resolver.load_assignments()
        manifest = build_feature_cache(
            dataset_path,
            resolver,
            cache_directory,
            molecule_cfg,
            protein_cfg,
            shard_rows=args.cache_shard_rows,
            feature_workers=args.cache_feature_workers,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if not args.allow_device_fallback:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != requested_devices:
            raise RuntimeError(
                f"正式训练要求 CUDA_VISIBLE_DEVICES={requested_devices}；"
                "CPU fixture 请显式使用 --allow-device-fallback"
            )
        expected_world = int(config["distributed"]["nproc_per_node"])
        if int(os.environ.get("WORLD_SIZE", "1")) != expected_world:
            raise RuntimeError(f"正式训练要求 torchrun world size={expected_world}")
        if torch.cuda.device_count() < expected_world:
            raise RuntimeError("可见 CUDA 设备数不足，拒绝静默降级")
    endpoint_dim = molecule_cfg.n_bits + 8
    edit_manifest: dict[str, Any] | None = None
    edit_dim = 512
    pretrained_protein_dim = 961
    if args.architecture == "m6_local_edit_pretrained_protein_fusion":
        if args.edit_feature_cache is None:
            raise RuntimeError("M6 必须提供 --edit-feature-cache")
        edit_manifest_path = args.edit_feature_cache / "manifest.json"
        edit_manifest = json.loads(edit_manifest_path.read_text(encoding="utf-8"))
        edit_dim = int(edit_manifest["edit_n_bits"])
        esm_payload = torch.load(
            edit_manifest["esm_features"], map_location="cpu", weights_only=True
        )
        pretrained_protein_dim = int(esm_payload["features"].shape[1])
    model = build_model(
        args.architecture,
        molecule_dim=endpoint_dim,
        protein_dim=protein_cfg.hashed_dimension,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        gnn_layers=args.gnn_layers,
        protein_kernels=args.protein_kernels,
        edit_dim=edit_dim,
        pretrained_protein_dim=pretrained_protein_dim,
    )
    cache_manifest_path = cache_directory / "manifest.json"
    use_cache = cache_manifest_path.exists() and not args.raw_feature_fallback
    if not use_cache and args.architecture != "m3_molecular_gnn_protein_cnn" and not args.raw_feature_fallback:
        raise RuntimeError(
            "全量 B2/M1/M2 训练要求先用 --build-cache-only 构建缓存；"
            "小数据调试可显式使用 --raw-feature-fallback"
        )
    if use_cache:
        cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
        expected_cache_fields = {
            "dataset_sha256": resolver.manifest["input_sha256"],
            "split_manifest_sha256": resolver.sha256,
            "molecule_config": json.loads(json.dumps(molecule_cfg.__dict__)),
            "protein_config": json.loads(json.dumps(protein_cfg.__dict__)),
        }
        for field, expected in expected_cache_fields.items():
            if cache_manifest.get(field) != expected:
                raise RuntimeError(f"特征缓存字段不兼容：{field}")
        datasets = {
            partition: CachedBatchIterableDataset(
                cache_directory,
                partition,
                args.architecture,
                batch_size=args.batch_size,
                seed=run_seed,
                equalize_ddp_steps=partition == "train",
                edit_cache_directory=args.edit_feature_cache,
            )
            for partition in ("train", "validation")
        }
        loaders = {
            partition: DataLoader(
                dataset,
                batch_size=None,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=False,
            )
            for partition, dataset in datasets.items()
        }
        class_counts = list(cache_manifest["class_counts"]["train"])
        cache_contract_sha256 = str(cache_manifest["cache_contract_sha256"])
        if edit_manifest is not None:
            cache_contract_sha256 = canonical_hash(
                {
                    "base": cache_contract_sha256,
                    "edit_manifest": sha256_file(args.edit_feature_cache / "manifest.json"),
                    "esm_features": edit_manifest["esm_features_sha256"],
                }
            )
    else:
        resolver.load_assignments()
        collate = graph_collate if args.architecture == "m3_molecular_gnn_protein_cnn" else None
        datasets = {
            partition: PartitionFeatureDataset(
                dataset_path,
                resolver,
                partition,
                args.architecture,
                molecule_cfg,
                protein_cfg,
            )
            for partition in ("train", "validation")
        }
        loaders = {
            partition: DataLoader(
                dataset,
                batch_size=args.batch_size,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                collate_fn=collate,
            )
            for partition, dataset in datasets.items()
        }
        class_counts = count_training_classes(dataset_path, resolver)
        cache_contract_sha256 = "raw_feature_fallback"
    if any(count == 0 for count in class_counts):
        raise RuntimeError(f"训练分区三类必须都有样本，当前计数：{class_counts}")
    class_count_tensor = torch.tensor(class_counts, dtype=torch.float32)
    class_weights = class_count_tensor.sum() / (3 * class_count_tensor)
    class_weights.clamp_(max=float(config["model"]["loss"]["class_weight_cap"]))
    class_weights /= class_weights.mean()
    training_cfg = config["training"]
    trainer = TrainerConfig(
        max_epochs=args.max_epochs or int(training_cfg["max_epochs"]),
        minimum_epochs=int(training_cfg["minimum_epochs"]),
        patience=int(training_cfg["early_stopping"]["patience"]),
        minimum_delta=float(training_cfg["early_stopping"]["minimum_delta"]),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation
        or int(config["hyperparameter_search"]["search_space"]["gradient_accumulation_steps"][0]),
        gradient_clip_norm=float(training_cfg["gradient_clip_norm"]),
        regression_loss_weight=args.regression_loss_weight,
        classification_loss_weight=args.classification_loss_weight,
        reverse_loss_weight=args.reverse_loss_weight,
        mixed_precision=str(training_cfg["mixed_precision"]),
        seed=run_seed,
    )
    feature_contract = {
        "molecule": molecule_cfg.__dict__,
        "protein": protein_cfg.__dict__,
        "architecture": args.architecture,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "gnn_layers": args.gnn_layers,
        "protein_kernels": args.protein_kernels,
        "local_edit": {
            "enabled": edit_manifest is not None,
            "edit_dim": edit_dim,
            "pretrained_protein_dim": pretrained_protein_dim,
            "manifest_sha256": sha256_file(args.edit_feature_cache / "manifest.json")
            if edit_manifest is not None
            else None,
        },
        "cache_assignment": datasets["train"].assignment_audit(
            int(os.environ.get("WORLD_SIZE", "1"))
        )
        if use_cache
        else {"mode": "raw_feature_fallback"},
    }
    result = train_model(
        model,
        loaders["train"],
        loaders["validation"],
        output_directory=args.output_dir,
        config=trainer,
        class_weights=class_weights,
        resume=args.resume,
        compatibility_hashes={
            "split_manifest": resolver.sha256,
            "dataset": resolver.manifest["input_sha256"],
            "features": canonical_hash(feature_contract),
            "feature_cache": cache_contract_sha256,
            "config": sha256_file(args.config),
        },
        registry_path=PROJECT_ROOT / config["paths"]["experiment_registry"],
        run_id=args.output_dir.name,
        model_metadata=feature_contract,
    )
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
