from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .data import make_directionless_pair_key, sha256_file, stable_hash


SPLIT_SCHEMA_VERSION = "1.0.0"
PARTITIONS = ("train", "validation", "test")
SPLIT_REQUIREMENTS: dict[str, list[str]] = {
    "compound_disjoint": ["molecule_id"],
    "scaffold_disjoint": ["scaffold_component"],
    "target_holdout": ["target_chembl_id"],
    "context_holdout": ["context_smiles"],
    "replacement_cold": ["undirected_replacement"],
    "sequence_cluster_holdout": ["sequence_cluster"],
    "double_cold_sequence_scaffold": ["sequence_cluster", "scaffold_component"],
    "double_cold_target_replacement": ["target_chembl_id", "undirected_replacement"],
}


class UnionFind:
    """Deterministic union-find whose representative is the minimum entity key."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}
        self.minimum: dict[str, str] = {}

    def add(self, value: str) -> None:
        if value not in self.parent:
            self.parent[value] = value
            self.size[value] = 1
            self.minimum[value] = value

    def find(self, value: str) -> str:
        self.add(value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: str, right: str) -> str:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return left_root
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]
        self.minimum[left_root] = min(self.minimum[left_root], self.minimum[right_root])
        return left_root

    def component_key(self, value: str, namespace: str) -> str:
        root = self.find(value)
        return f"{namespace}_{stable_hash(self.minimum[root], length=24)}"

    def keys(self) -> Iterator[str]:
        return iter(self.parent)


def _hashed_kmers(sequence: str, k: int) -> frozenset[int]:
    if len(sequence) < k:
        values = (sequence,)
    else:
        values = (sequence[index : index + k] for index in range(len(sequence) - k + 1))
    return frozenset(
        int.from_bytes(hashlib.blake2b(value.encode("ascii"), digest_size=8).digest(), "big")
        for value in values
    )


def cluster_sequences_minhash(
    sequence_by_sha256: Mapping[str, str],
    *,
    similarity_threshold: float = 0.30,
    kmer_size: int = 3,
    num_hashes: int = 64,
    bands: int = 16,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministic, dependency-free sequence clustering fallback.

    It clusters exact hashed k-mer Jaccard similarity, with bottom-k MinHash LSH
    used only to generate candidates.  It does *not* claim to be CD-HIT/MMseqs
    sequence identity.  A publication run should pass a frozen external mapping
    whenever identity/coverage semantics are required.
    """
    if not 0 <= similarity_threshold <= 1:
        raise ValueError("序列相似度阈值必须位于 [0, 1]")
    if num_hashes <= 0 or bands <= 0 or num_hashes % bands:
        raise ValueError("num_hashes 必须是 bands 的正整数倍")
    kmers = {
        sequence_hash: _hashed_kmers(sequence, kmer_size)
        for sequence_hash, sequence in sorted(sequence_by_sha256.items())
    }
    signatures: dict[str, tuple[int, ...]] = {}
    maximum = (1 << 64) - 1
    for sequence_hash, values in kmers.items():
        signature = tuple(sorted(values)[:num_hashes])
        signatures[sequence_hash] = signature + (maximum,) * (num_hashes - len(signature))
    union = UnionFind()
    for sequence_hash in sequence_by_sha256:
        union.add(sequence_hash)
    band_width = num_hashes // bands
    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
    compared: set[tuple[str, str]] = set()
    candidate_pairs = accepted_pairs = 0
    for sequence_hash in sorted(signatures):
        signature = signatures[sequence_hash]
        candidates: set[str] = set()
        for band in range(bands):
            start = band * band_width
            key = (band, signature[start : start + band_width])
            candidates.update(buckets[key])
            buckets[key].append(sequence_hash)
        for candidate in sorted(candidates):
            pair = tuple(sorted((sequence_hash, candidate)))
            if pair in compared:
                continue
            compared.add(pair)
            candidate_pairs += 1
            left, right = kmers[sequence_hash], kmers[candidate]
            denominator = len(left | right)
            similarity = len(left & right) / denominator if denominator else 1.0
            if similarity >= similarity_threshold:
                union.union(sequence_hash, candidate)
                accepted_pairs += 1
    mapping = {
        sequence_hash: union.component_key(sequence_hash, "seqc")
        for sequence_hash in sorted(sequence_by_sha256)
    }
    metadata = {
        "tool": "internal_deterministic_bottom_k_minhash_lsh",
        "metric": "exact_hashed_kmer_jaccard_after_lsh_candidate_generation",
        "is_sequence_identity": False,
        "similarity_threshold": similarity_threshold,
        "kmer_size": kmer_size,
        "num_hashes": num_hashes,
        "bands": bands,
        "sequence_count": len(sequence_by_sha256),
        "cluster_count": len(set(mapping.values())),
        "candidate_pairs": candidate_pairs,
        "accepted_pairs": accepted_pairs,
        "warning_zh": "该内置方法是可复现后备方案，不冒充 CD-HIT/MMseqs identity；论文主分析应传入外部冻结聚类。",
    }
    return mapping, metadata


def load_external_sequence_clusters(path: str | Path) -> tuple[dict[str, str], dict[str, Any]]:
    path = Path(path)
    table = pq.read_table(path) if path.suffix.lower() == ".parquet" else pacsv.read_csv(path)
    names = set(table.column_names)
    if not {"sequence_sha256", "sequence_cluster"} <= names:
        raise ValueError("外部序列聚类表必须含 sequence_sha256 和 sequence_cluster")
    mapping: dict[str, str] = {}
    for row in table.select(["sequence_sha256", "sequence_cluster"]).to_pylist():
        key, cluster = str(row["sequence_sha256"]), str(row["sequence_cluster"])
        if key in mapping and mapping[key] != cluster:
            raise ValueError(f"序列 {key} 被分配到多个外部簇")
        mapping[key] = cluster
    return mapping, {
        "tool": "external_frozen_mapping",
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "sequence_count": len(mapping),
        "cluster_count": len(set(mapping.values())),
    }


def _record_batches(
    path: Path,
    batch_rows: int,
    split_ids: Iterable[str] | None = None,
) -> Iterator[dict[str, Any]]:
    requested = set(split_ids or SPLIT_REQUIREMENTS)
    columns = [
        "directionless_pair_key",
        "source_molecule_id",
        "destination_molecule_id",
        "source_scaffold",
        "destination_scaffold",
        "target_chembl_id",
        "standard_type",
        "context_smiles",
        "undirected_replacement",
    ]
    if {"sequence_cluster_holdout", "double_cold_sequence_scaffold"} & requested:
        columns.extend(["sequence_sha256", "protein_sequence"])
    parquet = pq.ParquetFile(path)
    missing = set(columns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"建模数据集缺少拆分字段：{sorted(missing)}")
    for batch in parquet.iter_batches(batch_size=batch_rows, columns=columns):
        yield from batch.to_pylist()


def _merge_anchor_counts(union: UnionFind, anchors: Mapping[str, int], namespace: str) -> dict[str, int]:
    result: dict[str, int] = defaultdict(int)
    for anchor, count in anchors.items():
        result[union.component_key(anchor, namespace)] += count
    return dict(result)


def _normalized_ratios(ratios: Mapping[str, float]) -> dict[str, float]:
    if set(ratios) != set(PARTITIONS):
        raise ValueError(f"ratios 必须且只能包含 {PARTITIONS}")
    if any(float(ratios[name]) <= 0 for name in PARTITIONS):
        raise ValueError("每个 partition 的比例必须为正数")
    total = sum(float(ratios[name]) for name in PARTITIONS)
    return {name: float(ratios[name]) / total for name in PARTITIONS}


def assign_groups(
    group_counts: Mapping[str, int],
    ratios: Mapping[str, float],
    *,
    seed: int,
    split_id: str,
) -> tuple[dict[str, str], dict[str, int]]:
    ratios = _normalized_ratios(ratios)
    total = sum(group_counts.values())
    target = {name: ratios[name] * total for name in PARTITIONS}
    current = {name: 0 for name in PARTITIONS}
    assignments: dict[str, str] = {}
    groups = sorted(
        group_counts,
        key=lambda key: (
            -group_counts[key],
            stable_hash(seed, split_id, key, length=32),
        ),
    )
    for group in groups:
        count = group_counts[group]
        # Fill the partition with the greatest relative deficit.  The seeded
        # hash only resolves exact ties and therefore never changes group atoms.
        partition = max(
            PARTITIONS,
            key=lambda name: (
                (target[name] - current[name]) / max(target[name], 1.0),
                stable_hash(seed, split_id, group, name, length=16),
            ),
        )
        assignments[group] = partition
        current[partition] += count
    return assignments, current


@dataclass
class _PreparedGroups:
    row_count: int
    sequence_clusters: dict[str, str]
    sequence_metadata: dict[str, Any]
    group_counts: dict[str, dict[str, int]]
    compound_union: UnionFind
    scaffold_union: UnionFind
    sequence_scaffold_union: UnionFind
    target_replacement_union: UnionFind
    requested_splits: tuple[str, ...]
    input_passes: int


def _prepare_groups(
    records_factory: Callable[[], Iterable[Mapping[str, Any]]],
    *,
    external_sequence_clusters: Mapping[str, str] | None,
    sequence_cluster_metadata: Mapping[str, Any] | None,
    sequence_similarity_threshold: float,
    split_ids: Iterable[str] | None = None,
) -> _PreparedGroups:
    requested = tuple(dict.fromkeys(split_ids or SPLIT_REQUIREMENTS))
    unknown = set(requested) - set(SPLIT_REQUIREMENTS)
    if unknown:
        raise ValueError(f"未知 split ID：{sorted(unknown)}")
    if not requested:
        raise ValueError("至少选择一种 split")
    need_compound = "compound_disjoint" in requested
    need_scaffold = bool(
        {"scaffold_disjoint", "double_cold_sequence_scaffold"} & set(requested)
    )
    need_sequence = bool(
        {"sequence_cluster_holdout", "double_cold_sequence_scaffold"} & set(requested)
    )
    need_sequence_scaffold = "double_cold_sequence_scaffold" in requested
    need_target_replacement = "double_cold_target_replacement" in requested
    compound = UnionFind()
    scaffold = UnionFind()
    target_replacement = UnionFind()
    simple_fields = {
        "target_holdout": "target_chembl_id",
        "context_holdout": "context_smiles",
        "replacement_cold": "undirected_replacement",
    }
    simple_counts: dict[str, dict[str, int]] = {
        split_id: defaultdict(int) for split_id in requested if split_id in simple_fields
    }
    compound_anchors: dict[str, int] = defaultdict(int)
    scaffold_anchors: dict[str, int] = defaultdict(int)
    target_replacement_anchors: dict[str, int] = defaultdict(int)
    sequence_by_hash: dict[str, str] = {}
    sequence_hash_counts: dict[str, int] = defaultdict(int)
    target_sequence_hash: dict[str, str] = {}
    row_count = 0
    for row in records_factory():
        row_count += 1
        source_molecule = str(row["source_molecule_id"])
        destination_molecule = str(row["destination_molecule_id"])
        source_scaffold = str(row["source_scaffold"])
        destination_scaffold = str(row["destination_scaffold"])
        target = str(row["target_chembl_id"])
        replacement = str(row["undirected_replacement"])
        expected_pair_key = make_directionless_pair_key(
            target_chembl_id=target,
            standard_type=str(row["standard_type"]),
            context_smiles=str(row["context_smiles"]),
            source_molecule_id=source_molecule,
            destination_molecule_id=destination_molecule,
            source_scaffold=source_scaffold,
            destination_scaffold=destination_scaffold,
            undirected_replacement=replacement,
        )
        if str(row["directionless_pair_key"]) != expected_pair_key:
            raise AssertionError(
                "directionless_pair_key 与方向无关实体不一致；拒绝可能把正反向样本拆开的输入"
            )
        if need_sequence:
            sequence_hash = str(row["sequence_sha256"])
            sequence = str(row["protein_sequence"])
            previous_sequence = target_sequence_hash.setdefault(target, sequence_hash)
            if previous_sequence != sequence_hash:
                raise AssertionError(f"同一 target {target} 映射到多个蛋白序列")
            if sequence_hash in sequence_by_hash and sequence_by_hash[sequence_hash] != sequence:
                raise AssertionError("相同 sequence_sha256 对应不同序列")
            sequence_by_hash[sequence_hash] = sequence
            sequence_hash_counts[sequence_hash] += 1
        if need_compound:
            compound.union(source_molecule, destination_molecule)
            compound_anchors[source_molecule] += 1
        if need_scaffold:
            scaffold.union(source_scaffold, destination_scaffold)
            scaffold_anchors[source_scaffold] += 1
        if need_target_replacement:
            target_key = "target_chembl_id::" + target
            replacement_key = "undirected_replacement::" + replacement
            target_replacement.union(target_key, replacement_key)
            target_replacement_anchors[target_key] += 1
        for split_id, field in simple_fields.items():
            if split_id in simple_counts:
                simple_counts[split_id][str(row[field])] += 1

    sequence_clusters: dict[str, str] = {}
    sequence_metadata: dict[str, Any] = {"tool": "not_required_for_selected_splits"}
    if need_sequence:
        if external_sequence_clusters is None:
            sequence_clusters, sequence_metadata = cluster_sequences_minhash(
                sequence_by_hash, similarity_threshold=sequence_similarity_threshold
            )
        else:
            missing = set(sequence_by_hash) - set(external_sequence_clusters)
            if missing:
                raise ValueError(f"外部序列聚类缺少 {len(missing)} 条序列")
            sequence_clusters = {
                key: str(external_sequence_clusters[key]) for key in sequence_by_hash
            }
            sequence_metadata = dict(sequence_cluster_metadata or {})
            sequence_metadata.setdefault("tool", "external_frozen_mapping")
            sequence_metadata["sequence_count"] = len(sequence_clusters)
            sequence_metadata["cluster_count"] = len(set(sequence_clusters.values()))

    sequence_scaffold = UnionFind()
    sequence_counts: dict[str, int] = defaultdict(int)
    sequence_scaffold_anchors: dict[str, int] = defaultdict(int)
    if "sequence_cluster_holdout" in requested:
        for sequence_hash, count in sequence_hash_counts.items():
            sequence_counts[sequence_clusters[sequence_hash]] += count
    if need_sequence_scaffold:
        for row in records_factory():
            cluster = sequence_clusters[str(row["sequence_sha256"])]
            sequence_key = "sequence_cluster::" + cluster
            source_component = scaffold.component_key(str(row["source_scaffold"]), "scafc")
            destination_component = scaffold.component_key(
                str(row["destination_scaffold"]), "scafc"
            )
            source_key = "scaffold_component::" + source_component
            destination_key = "scaffold_component::" + destination_component
            sequence_scaffold.union(sequence_key, source_key)
            sequence_scaffold.union(sequence_key, destination_key)
            sequence_scaffold_anchors[sequence_key] += 1

    group_counts = {name: dict(counts) for name, counts in simple_counts.items()}
    if need_compound:
        group_counts["compound_disjoint"] = _merge_anchor_counts(
            compound, compound_anchors, "cmpc"
        )
    if "scaffold_disjoint" in requested:
        group_counts["scaffold_disjoint"] = _merge_anchor_counts(
            scaffold, scaffold_anchors, "scafc"
        )
    if "sequence_cluster_holdout" in requested:
        group_counts["sequence_cluster_holdout"] = dict(sequence_counts)
    if need_sequence_scaffold:
        group_counts["double_cold_sequence_scaffold"] = _merge_anchor_counts(
            sequence_scaffold, sequence_scaffold_anchors, "seqscafc"
        )
    if need_target_replacement:
        group_counts["double_cold_target_replacement"] = _merge_anchor_counts(
            target_replacement, target_replacement_anchors, "targc"
        )
    if any(sum(counts.values()) != row_count for counts in group_counts.values()):
        raise AssertionError("至少一个 split 的 group 行数不能覆盖完整输入")
    return _PreparedGroups(
        row_count=row_count,
        sequence_clusters=sequence_clusters,
        sequence_metadata=sequence_metadata,
        group_counts=group_counts,
        compound_union=compound,
        scaffold_union=scaffold,
        sequence_scaffold_union=sequence_scaffold,
        target_replacement_union=target_replacement,
        requested_splits=requested,
        input_passes=2 if need_sequence_scaffold else 1,
    )


def _write_rows_streaming(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    schema: pa.Schema,
    *,
    batch_rows: int,
) -> tuple[str, int]:
    """Write large mappings without materialising a second Python list."""
    if batch_rows <= 0:
        raise ValueError("mapping_batch_rows 必须为正数")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=True)
    buffer: list[Mapping[str, Any]] = []
    count = 0
    try:
        for row in rows:
            buffer.append(row)
            if len(buffer) >= batch_rows:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                count += len(buffer)
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            count += len(buffer)
    finally:
        writer.close()
    return sha256_file(path), count


def _entity_rows(
    split_id: str,
    prepared: _PreparedGroups,
    assignments: Mapping[str, str],
) -> Iterator[dict[str, str]]:
    if split_id == "compound_disjoint":
        for key in prepared.compound_union.keys():
            group = prepared.compound_union.component_key(key, "cmpc")
            yield {"entity_type": "molecule_id", "entity_key": key, "group_key": group, "partition": assignments[group]}
    elif split_id == "scaffold_disjoint":
        for key in prepared.scaffold_union.keys():
            group = prepared.scaffold_union.component_key(key, "scafc")
            yield {"entity_type": "scaffold", "entity_key": key, "group_key": group, "partition": assignments[group]}
    elif split_id == "double_cold_sequence_scaffold":
        for key in prepared.sequence_scaffold_union.keys():
            group = prepared.sequence_scaffold_union.component_key(key, "seqscafc")
            entity_type, entity_key = key.split("::", 1)
            yield {"entity_type": entity_type, "entity_key": entity_key, "group_key": group, "partition": assignments[group]}
    elif split_id == "double_cold_target_replacement":
        for key in prepared.target_replacement_union.keys():
            group = prepared.target_replacement_union.component_key(key, "targc")
            entity_type, entity_key = key.split("::", 1)
            yield {"entity_type": entity_type, "entity_key": entity_key, "group_key": group, "partition": assignments[group]}


def _canonical_json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _materialize_manifests(
    prepared: _PreparedGroups,
    output_root: Path,
    *,
    seed: int,
    ratios: Mapping[str, float],
    ratio_tolerance: float,
    fail_on_ratio_drift: bool,
    input_path: str,
    input_sha256: str,
    mapping_batch_rows: int = 65_536,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    index_path = output_root / "split_manifest_index.json"
    previous_index: dict[str, Any] | None = None
    if index_path.exists():
        previous_index = json.loads(index_path.read_text(encoding="utf-8"))
        if (
            previous_index.get("input_sha256") != input_sha256
            or int(previous_index.get("seed", -1)) != seed
        ):
            raise ValueError("输出目录已有不同 input_sha256 或 seed 的 split，拒绝混合清单")
    sequence_cluster_path: Path | None = None
    sequence_cluster_sha256: str | None = None
    if prepared.sequence_clusters:
        sequence_cluster_path = output_root / "sequence_clusters.parquet"
        sequence_cluster_sha256, _ = _write_rows_streaming(
            sequence_cluster_path,
            (
                {"sequence_sha256": key, "sequence_cluster": value}
                for key, value in sorted(prepared.sequence_clusters.items())
            ),
            pa.schema([("sequence_sha256", pa.string()), ("sequence_cluster", pa.string())]),
            batch_rows=mapping_batch_rows,
        )
    normalized_ratios = _normalized_ratios(ratios)
    manifests: dict[str, dict[str, Any]] = {}
    for split_id in prepared.requested_splits:
        counts = prepared.group_counts[split_id]
        assignments, partition_rows = assign_groups(counts, normalized_ratios, seed=seed, split_id=split_id)
        achieved = {
            name: partition_rows[name] / prepared.row_count if prepared.row_count else 0.0
            for name in PARTITIONS
        }
        drift = {name: abs(achieved[name] - normalized_ratios[name]) for name in PARTITIONS}
        split_dir = output_root / split_id
        split_dir.mkdir(parents=True, exist_ok=True)
        assignment_path = split_dir / "group_assignments.parquet"
        assignment_sha256, assignment_count = _write_rows_streaming(
            assignment_path,
            (
                {"group_key": key, "partition": assignments[key], "row_count": counts[key]}
                for key in assignments
            ),
            pa.schema(
                [("group_key", pa.string()), ("partition", pa.string()), ("row_count", pa.int64())]
            ),
            batch_rows=mapping_batch_rows,
        )
        entity_path = split_dir / "entity_to_group.parquet"
        entity_sha256 = None
        entity_count = 0
        if split_id in {
            "compound_disjoint",
            "scaffold_disjoint",
            "double_cold_sequence_scaffold",
            "double_cold_target_replacement",
        }:
            entity_sha256, entity_count = _write_rows_streaming(
                entity_path,
                _entity_rows(split_id, prepared, assignments),
                pa.schema(
                    [
                        ("entity_type", pa.string()),
                        ("entity_key", pa.string()),
                        ("group_key", pa.string()),
                        ("partition", pa.string()),
                    ]
                ),
                batch_rows=mapping_batch_rows,
            )
        largest_group_rows = max(counts.values(), default=0)
        largest_group_fraction = (
            largest_group_rows / prepared.row_count if prepared.row_count else 0.0
        )
        largest_allowed_partition_rows = max(
            (normalized_ratios[name] + ratio_tolerance) * prepared.row_count
            for name in PARTITIONS
        )
        giant_component_violation = largest_group_rows > largest_allowed_partition_rows
        ratio_failed = any(value > ratio_tolerance for value in drift.values())
        state_entity_count = {
            "compound_disjoint": len(prepared.compound_union.parent),
            "scaffold_disjoint": len(prepared.scaffold_union.parent),
            "target_holdout": len(counts),
            "context_holdout": len(counts),
            "replacement_cold": len(counts),
            "sequence_cluster_holdout": len(prepared.sequence_clusters),
            "double_cold_sequence_scaffold": len(prepared.sequence_scaffold_union.parent),
            "double_cold_target_replacement": len(prepared.target_replacement_union.parent),
        }[split_id]
        failure_reason = None
        if ratio_failed:
            failure_reason = (
                "存在无法放入任何 partition 容差上界的巨大连通分量"
                if giant_component_violation
                else "完整实体分组的确定性分配未达到比例容差；不得切断实体，需审查任务定义或更强组级优化器"
            )
        manifest: dict[str, Any] = {
            "schema_version": SPLIT_SCHEMA_VERSION,
            "split_id": split_id,
            "seed": seed,
            "algorithm": "entity_group_or_bipartite_connected_component_then_deterministic_deficit_fill",
            "input_path": input_path,
            "input_sha256": input_sha256,
            "input_rows": prepared.row_count,
            "target_ratios": normalized_ratios,
            "partition_rows": partition_rows,
            "achieved_ratios": achieved,
            "absolute_ratio_drift": drift,
            "ratio_tolerance": ratio_tolerance,
            "group_count": len(counts),
            "largest_group_rows": largest_group_rows,
            "largest_group_fraction": largest_group_fraction,
            "largest_allowed_partition_rows_at_tolerance": largest_allowed_partition_rows,
            "giant_component_violation_is_mathematically_unavoidable": giant_component_violation,
            "ratio_tolerance_passed": not ratio_failed,
            "failure_reason_zh": failure_reason,
            "required_zero_overlap": SPLIT_REQUIREMENTS[split_id],
            "group_assignments": str(assignment_path.resolve()),
            "group_assignments_sha256": assignment_sha256,
            "group_assignment_rows": assignment_count,
            "entity_to_group": str(entity_path.resolve()) if entity_count else None,
            "entity_to_group_sha256": entity_sha256,
            "entity_to_group_rows": entity_count,
            "sequence_clusters": str(sequence_cluster_path.resolve()) if sequence_cluster_path else None,
            "sequence_clusters_sha256": sequence_cluster_sha256,
            "sequence_clustering": prepared.sequence_metadata,
            "complexity_audit": {
                "input_parquet_row_passes": prepared.input_passes,
                "input_checksum_byte_passes": 1,
                "time_complexity": "O(N·alpha(E) + G·log(G))；简单 holdout 无并查集时为 O(N + G·log(G))",
                "resident_state_entity_count": state_entity_count,
                "memory_complexity": "O(E + G)；assignment/entity Parquet 以固定批次流式写出，不再构造百万行副本列表",
                "mapping_batch_rows": mapping_batch_rows,
                "note_zh": "Python 字符串和字典常数开销依赖运行时；建议每个大型 split 单独进程运行并记录外部峰值 RSS。",
            },
            "fitted_partition_contract": {
                "preprocessors": "train",
                "label_derived_features": "train",
                "calibration": "validation",
            },
            "leakage_audit": {
                "row_partition_exclusivity": "passed_by_one_group_one_partition_assignment",
                "row_partition_union": sum(partition_rows.values()) == prepared.row_count,
                "entity_zero_overlap": True,
                "reverse_replacement_colocation": "passed_by_direction-invariant grouping keys",
                "double_cold_all_constraints": split_id.startswith("double_cold") or None,
            },
            "status": "passed",
        }
        if ratio_failed:
            manifest["status"] = (
                "failed_ratio_tolerance"
                if fail_on_ratio_drift
                else "diagnostic_only_ratio_tolerance"
            )
        manifest["manifest_sha256"] = _canonical_json_hash(manifest)
        (split_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifests[split_id] = manifest
    completed_splits = dict(previous_index.get("splits", {})) if previous_index else {}
    completed_splits.update(
        {name: str((output_root / name / "manifest.json").resolve()) for name in manifests}
    )
    completed_status = {
        name: json.loads(Path(path).read_text(encoding="utf-8"))["status"]
        for name, path in completed_splits.items()
        if Path(path).exists()
    }
    failed = sorted(name for name, status in completed_status.items() if status != "passed")
    index = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "seed": seed,
        "input_path": input_path,
        "input_sha256": input_sha256,
        "input_rows": prepared.row_count,
        "split_count": len(completed_splits),
        "requested_splits": list(completed_splits),
        "last_requested_splits": list(prepared.requested_splits),
        "last_run_input_passes": prepared.input_passes,
        "input_passes": prepared.input_passes,
        "splits": completed_splits,
        "failed_splits": failed,
        "sequence_clustering": prepared.sequence_metadata,
    }
    index["manifest_sha256"] = _canonical_json_hash(index)
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    current_failed = [
        name for name, manifest in manifests.items() if manifest["status"] != "passed"
    ]
    if current_failed and fail_on_ratio_drift:
        raise RuntimeError(
            "以下 split 超出比例容差，已写入失败 manifest，拒绝静默切断实体："
            + ", ".join(current_failed)
        )
    return index


def build_split_manifests(
    dataset_path: str | Path,
    output_root: str | Path,
    *,
    seed: int = 20260731,
    ratios: Mapping[str, float] | None = None,
    ratio_tolerance: float = 0.03,
    fail_on_ratio_drift: bool = True,
    batch_rows: int = 65_536,
    external_sequence_cluster_path: str | Path | None = None,
    external_sequence_cluster_metadata: Mapping[str, Any] | None = None,
    sequence_similarity_threshold: float = 0.30,
    split_ids: Iterable[str] | None = None,
    mapping_batch_rows: int = 65_536,
) -> dict[str, Any]:
    dataset_path = Path(dataset_path)
    selected_splits = tuple(dict.fromkeys(split_ids or SPLIT_REQUIREMENTS))
    needs_sequence = bool(
        {"sequence_cluster_holdout", "double_cold_sequence_scaffold"}
        & set(selected_splits)
    )
    if external_sequence_cluster_path and needs_sequence:
        external, sequence_metadata = load_external_sequence_clusters(external_sequence_cluster_path)
        sequence_metadata.update(dict(external_sequence_cluster_metadata or {}))
    else:
        external = sequence_metadata = None
    factory = lambda: _record_batches(dataset_path, batch_rows, selected_splits)
    prepared = _prepare_groups(
        factory,
        external_sequence_clusters=external,
        sequence_cluster_metadata=sequence_metadata,
        sequence_similarity_threshold=sequence_similarity_threshold,
        split_ids=selected_splits,
    )
    return _materialize_manifests(
        prepared,
        Path(output_root),
        seed=seed,
        ratios=ratios or {"train": 0.8, "validation": 0.1, "test": 0.1},
        ratio_tolerance=ratio_tolerance,
        fail_on_ratio_drift=fail_on_ratio_drift,
        input_path=str(dataset_path.resolve()),
        input_sha256=sha256_file(dataset_path),
        mapping_batch_rows=mapping_batch_rows,
    )


def build_split_manifests_from_records(
    records: Iterable[Mapping[str, Any]],
    output_root: str | Path,
    *,
    seed: int = 20260731,
    ratios: Mapping[str, float] | None = None,
    ratio_tolerance: float = 0.03,
    fail_on_ratio_drift: bool = True,
    external_sequence_clusters: Mapping[str, str] | None = None,
    sequence_similarity_threshold: float = 0.30,
    input_sha256: str | None = None,
    split_ids: Iterable[str] | None = None,
    mapping_batch_rows: int = 65_536,
) -> dict[str, Any]:
    frozen = [dict(row) for row in records]
    factory = lambda: iter(frozen)
    prepared = _prepare_groups(
        factory,
        external_sequence_clusters=external_sequence_clusters,
        sequence_cluster_metadata={"tool": "external_fixture_mapping"}
        if external_sequence_clusters is not None
        else None,
        sequence_similarity_threshold=sequence_similarity_threshold,
        split_ids=split_ids,
    )
    digest = input_sha256 or _canonical_json_hash(frozen)
    return _materialize_manifests(
        prepared,
        Path(output_root),
        seed=seed,
        ratios=ratios or {"train": 0.8, "validation": 0.1, "test": 0.1},
        ratio_tolerance=ratio_tolerance,
        fail_on_ratio_drift=fail_on_ratio_drift,
        input_path="in-memory-fixture",
        input_sha256=digest,
        mapping_batch_rows=mapping_batch_rows,
    )
