"""冻结建模数据、split 与特征缓存的独立只读审计。

本模块刻意不调用 split 生成器或训练脚本中的 ``PartitionResolver``，也不采信
manifest 的 ``leakage_audit`` 自报字段。所有结论均由冻结文件重新计算。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow.parquet as pq


PARTITIONS = ("train", "validation", "test")
AUDIT_SCHEMA_VERSION = "1.0.0"


def _sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _stable_hash(*parts: object, length: int = 32) -> str:
    payload = "\x1f".join("" if part is None else str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _canonical_replacement(left: object, right: object) -> str:
    first, second = sorted((str(left), str(right)))
    return f"{first}<=>{second}"


def _directionless_key(row: Mapping[str, Any], replacement: str) -> str:
    molecules = sorted(
        (str(row["source_molecule_id"]), str(row["destination_molecule_id"]))
    )
    scaffolds = sorted((str(row["source_scaffold"]), str(row["destination_scaffold"])))
    return _stable_hash(
        "evidence",
        row["target_chembl_id"],
        row["standard_type"],
        row["context_smiles"],
        *molecules,
        *scaffolds,
        replacement,
        length=32,
    )


def _resolve_path(value: str | Path, *, relative_to: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (relative_to / path).resolve()


def _resolve_contained_path(value: str | Path, *, root: Path) -> Path:
    path = _resolve_path(value, relative_to=root)
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"缓存 payload 路径越界：{value}") from exc
    return path


def _read_unique_mapping(
    path: Path,
    key_columns: tuple[str, ...],
    value_columns: tuple[str, ...],
) -> tuple[dict[Any, Any], list[str]]:
    table = pq.read_table(path, columns=[*key_columns, *value_columns])
    result: dict[Any, Any] = {}
    errors: list[str] = []
    for row in table.to_pylist():
        key_values = tuple(str(row[name]) for name in key_columns)
        value_values = tuple(str(row[name]) for name in value_columns)
        key: Any = key_values[0] if len(key_values) == 1 else key_values
        value: Any = value_values[0] if len(value_values) == 1 else value_values
        previous = result.get(key)
        if previous is not None:
            if previous != value:
                errors.append(f"键 {key!r} 同时映射到 {previous!r} 与 {value!r}")
            else:
                errors.append(f"键 {key!r} 在冻结映射表中重复出现")
        else:
            result[key] = value
    return result, errors


class _UnionFind:
    """仅供审计端重建 scaffold 连通分量，不依赖生产 split 实现。"""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            # 根的选择不影响最终以 component 最小实体命名的审计结果。
            self.parent[max(left_root, right_root)] = min(left_root, right_root)

    def component_names(self) -> dict[str, str]:
        members: dict[str, list[str]] = defaultdict(list)
        for value in self.parent:
            members[self.find(value)].append(value)
        result: dict[str, str] = {}
        for values in members.values():
            name = "scafc_" + _stable_hash(min(values), length=24)
            result.update({value: name for value in values})
        return result


def _check(
    checks: list[dict[str, Any]],
    check_id: str,
    passed: bool,
    evidence_zh: str,
    **details: Any,
) -> None:
    checks.append(
        {
            "id": check_id,
            "status": "passed" if passed else "failed",
            "evidence_zh": evidence_zh,
            **details,
        }
    )


def _load_split_contract(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {
        "split_id",
        "input_path",
        "input_sha256",
        "input_rows",
        "partition_rows",
        "group_assignments",
        "group_assignments_sha256",
    }
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"split manifest 缺少必要字段：{sorted(missing)}")
    return manifest


def _cache_contract_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    payload = {
        key: value
        for key, value in manifest.items()
        if key
        not in {
            "feature_generation_execution",
            "build_observations",
            "shards",
            "protein_features",
            "cache_contract_sha256",
        }
    }
    payload["shards"] = {
        partition: [
            {
                "path": shard["path"],
                "rows": shard["rows"],
                "content_sha256": shard["content_sha256"],
            }
            for shard in manifest["shards"][partition]
        ]
        for partition in PARTITIONS
    }
    payload["protein_features"] = {
        key: value
        for key, value in manifest["protein_features"].items()
        if key != "sha256"
    }
    return payload


def _audit_cache(
    cache_directory: Path,
    split_manifest_path: Path,
    dataset_sha256: str,
    recomputed_partition_rows: Mapping[str, int],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    manifest_path = cache_directory / "manifest.json"
    if not manifest_path.is_file():
        _check(checks, "cache_manifest_present", False, "特征缓存缺少 manifest.json")
        return {"path": str(cache_directory), "audited": False}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_split_sha = _sha256_file(split_manifest_path)
    contract_ok = (
        manifest.get("dataset_sha256") == dataset_sha256
        and manifest.get("split_manifest_sha256") == expected_split_sha
    )
    _check(
        checks,
        "cache_upstream_hash_contract",
        contract_ok,
        "缓存绑定的 dataset 与 split manifest 哈希均与冻结上游一致"
        if contract_ok
        else "缓存绑定的 dataset 或 split manifest 哈希与冻结上游不一致",
        observed_dataset_sha256=manifest.get("dataset_sha256"),
        observed_split_manifest_sha256=manifest.get("split_manifest_sha256"),
        expected_dataset_sha256=dataset_sha256,
        expected_split_manifest_sha256=expected_split_sha,
    )
    observed_rows = {name: int(manifest.get("partition_rows", {}).get(name, -1)) for name in PARTITIONS}
    row_contract_ok = observed_rows == dict(recomputed_partition_rows)
    _check(
        checks,
        "cache_partition_row_contract",
        row_contract_ok,
        "缓存分区行数与从冻结数据重算的行数完全一致"
        if row_contract_ok
        else "缓存分区行数与从冻结数据重算的行数不一致",
        observed=observed_rows,
        expected=dict(recomputed_partition_rows),
    )
    shard_errors: list[str] = []
    shard_rows: Counter[str] = Counter()
    shard_count = 0
    for partition in PARTITIONS:
        for shard in manifest.get("shards", {}).get(partition, []):
            shard_count += 1
            try:
                path = _resolve_contained_path(shard["path"], root=cache_directory)
            except ValueError as exc:
                shard_errors.append(str(exc))
                continue
            shard_rows[partition] += int(shard.get("rows", -1))
            if not path.is_file():
                shard_errors.append(f"缺少 {partition} shard：{path}")
            elif _sha256_file(path) != shard.get("sha256"):
                shard_errors.append(f"{partition} shard 字节哈希不一致：{path.name}")
    protein = manifest.get("protein_features", {})
    try:
        protein_path = _resolve_contained_path(protein.get("path", ""), root=cache_directory)
    except ValueError as exc:
        shard_errors.append(str(exc))
        protein_path = cache_directory / "__invalid_outside_payload__"
    if not protein_path.is_file():
        shard_errors.append(f"缺少蛋白特征文件：{protein_path}")
    elif _sha256_file(protein_path) != protein.get("sha256"):
        shard_errors.append("蛋白特征文件字节哈希不一致")
    shard_row_ok = dict(shard_rows) == dict(recomputed_partition_rows)
    _check(
        checks,
        "cache_shard_files_and_rows",
        not shard_errors and shard_row_ok,
        f"逐一验证 {shard_count} 个 shard 与蛋白特征文件，且 shard 行数和匹配"
        if not shard_errors and shard_row_ok
        else "缓存 shard 文件哈希、存在性或行数合同失败",
        errors=shard_errors[:50],
        shard_rows={name: shard_rows[name] for name in PARTITIONS},
        expected_rows=dict(recomputed_partition_rows),
    )
    try:
        recomputed_contract = _canonical_hash(_cache_contract_payload(manifest))
        cache_contract_ok = recomputed_contract == manifest.get("cache_contract_sha256")
    except (KeyError, TypeError, ValueError) as error:
        recomputed_contract = None
        cache_contract_ok = False
        shard_errors.append(f"无法重算 cache contract：{error}")
    _check(
        checks,
        "cache_manifest_contract_hash",
        cache_contract_ok,
        "cache contract 的规范化 JSON 哈希重算一致"
        if cache_contract_ok
        else "cache contract 的规范化 JSON 哈希重算不一致",
        observed=manifest.get("cache_contract_sha256"),
        recomputed=recomputed_contract,
    )
    return {
        "path": str(cache_directory.resolve()),
        "audited": True,
        "shard_count": shard_count,
        "manifest_path": str(manifest_path.resolve()),
    }


def audit_model_split(
    dataset_path: str | Path,
    split_manifest_path: str | Path,
    *,
    cache_directory: str | Path | None = None,
    batch_rows: int = 65_536,
    temporary_directory: str | Path | None = None,
) -> dict[str, Any]:
    """独立重算 split/leakage/cache 合同，始终返回完整、可机读的结果。"""
    dataset_path = Path(dataset_path).resolve()
    split_manifest_path = Path(split_manifest_path).resolve()
    manifest = _load_split_contract(split_manifest_path)
    checks: list[dict[str, Any]] = []
    dataset_sha256 = _sha256_file(dataset_path)
    _check(
        checks,
        "dataset_frozen_hash",
        dataset_sha256 == manifest["input_sha256"],
        "数据集真实字节哈希与 split manifest 一致"
        if dataset_sha256 == manifest["input_sha256"]
        else "数据集真实字节哈希与 split manifest 不一致",
        observed=dataset_sha256,
        expected=manifest["input_sha256"],
    )
    base = split_manifest_path.parent
    assignment_path = _resolve_path(manifest["group_assignments"], relative_to=base)
    assignment_sha256 = _sha256_file(assignment_path)
    _check(
        checks,
        "group_assignment_frozen_hash",
        assignment_sha256 == manifest["group_assignments_sha256"],
        "group assignment 真实字节哈希与 manifest 一致"
        if assignment_sha256 == manifest["group_assignments_sha256"]
        else "group assignment 真实字节哈希与 manifest 不一致",
        observed=assignment_sha256,
        expected=manifest["group_assignments_sha256"],
    )
    group_partition, group_mapping_errors = _read_unique_mapping(
        assignment_path, ("group_key",), ("partition",)
    )
    invalid_partitions = sorted(
        {value for value in group_partition.values() if value not in PARTITIONS}
    )
    _check(
        checks,
        "group_assignment_is_function",
        not group_mapping_errors and not invalid_partitions,
        "每个 group 唯一映射到一个合法分区"
        if not group_mapping_errors and not invalid_partitions
        else "group assignment 存在一对多映射或非法分区",
        errors=group_mapping_errors[:50],
        invalid_partitions=invalid_partitions,
    )

    entity_partition: dict[tuple[str, str], str] = {}
    entity_group: dict[tuple[str, str], str] = {}
    entity_errors: list[str] = []
    entity_path_value = manifest.get("entity_to_group")
    if entity_path_value:
        entity_path = _resolve_path(entity_path_value, relative_to=base)
        expected_sha = manifest.get("entity_to_group_sha256")
        actual_sha = _sha256_file(entity_path)
        _check(
            checks,
            "entity_mapping_frozen_hash",
            actual_sha == expected_sha,
            "entity mapping 真实字节哈希与 manifest 一致"
            if actual_sha == expected_sha
            else "entity mapping 真实字节哈希与 manifest 不一致",
            observed=actual_sha,
            expected=expected_sha,
        )
        table = pq.read_table(
            entity_path,
            columns=["entity_type", "entity_key", "group_key", "partition"],
        )
        for row in table.to_pylist():
            key = (str(row["entity_type"]), str(row["entity_key"]))
            group = str(row["group_key"])
            partition = str(row["partition"])
            if key in entity_partition:
                if entity_partition[key] != partition:
                    entity_errors.append(f"实体 {key!r} 跨 {entity_partition[key]} / {partition}")
                else:
                    entity_errors.append(f"实体 {key!r} 在 entity mapping 中重复出现")
            entity_partition[key] = partition
            entity_group[key] = group
            if group_partition.get(group) != partition:
                entity_errors.append(f"实体 {key!r} 的 partition 与 group assignment 不一致")
        _check(
            checks,
            "entity_mapping_is_function",
            not entity_errors,
            "entity mapping 唯一且与 group assignment 一致"
            if not entity_errors
            else "entity mapping 存在跨分区或与 group assignment 不一致",
            errors=entity_errors[:50],
        )

    sequence_clusters: dict[str, str] = {}
    sequence_path_value = manifest.get("sequence_clusters")
    if sequence_path_value:
        sequence_path = _resolve_path(sequence_path_value, relative_to=base)
        sequence_clusters, sequence_errors = _read_unique_mapping(
            sequence_path, ("sequence_sha256",), ("sequence_cluster",)
        )
        sequence_sha = _sha256_file(sequence_path)
        expected_sequence_sha = manifest.get("sequence_clusters_sha256")
        sequence_hash_ok = expected_sequence_sha is None or sequence_sha == expected_sequence_sha
        _check(
            checks,
            "sequence_cluster_mapping_contract",
            not sequence_errors and sequence_hash_ok,
            "序列到簇的映射唯一且冻结哈希一致"
            if not sequence_errors and sequence_hash_ok
            else "序列到簇的映射一对多或冻结哈希不一致",
            errors=sequence_errors[:50],
            observed_sha256=sequence_sha,
            expected_sha256=expected_sequence_sha,
        )

    split_id = str(manifest["split_id"])
    columns = {
        "model_row_id",
        "directionless_pair_key",
        "source_molecule_id",
        "destination_molecule_id",
        "source_scaffold",
        "destination_scaffold",
        "target_chembl_id",
        "standard_type",
        "context_smiles",
        "source_fragment",
        "destination_fragment",
        "undirected_replacement",
        "sequence_sha256",
    }
    schema_names = set(pq.ParquetFile(dataset_path).schema_arrow.names)
    missing_columns = sorted(columns - schema_names)
    if missing_columns:
        raise ValueError(f"数据集缺少独立审计字段：{missing_columns}")

    # double-cold sequence/scaffold 需要先独立重建 scaffold 连通分量。
    scaffold_components: dict[str, str] = {}
    if split_id == "double_cold_sequence_scaffold":
        union = _UnionFind()
        parquet = pq.ParquetFile(dataset_path)
        for batch in parquet.iter_batches(
            batch_size=batch_rows,
            columns=["source_scaffold", "destination_scaffold"],
        ):
            for row in batch.to_pylist():
                union.union(str(row["source_scaffold"]), str(row["destination_scaffold"]))
        scaffold_components = union.component_names()

    partition_rows: Counter[str] = Counter()
    group_rows: Counter[str] = Counter()
    row_errors: list[str] = []
    entity_partitions_seen: dict[tuple[str, str], str] = {}
    entity_crossings: list[str] = []
    canonical_errors: list[str] = []
    input_rows = 0
    reverse_conflict_count = 0
    temp_parent = Path(temporary_directory).resolve() if temporary_directory else None
    if temp_parent is not None:
        temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bioisostere-audit-", dir=temp_parent) as temp:
        connection = sqlite3.connect(Path(temp) / "reverse_pairs.sqlite")
        connection.execute(
            "CREATE TABLE reverse_pairs (pair_key TEXT PRIMARY KEY, partition TEXT NOT NULL, conflicted INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID"
        )
        pending_reverse: list[tuple[str, str]] = []

        def resolve(row: Mapping[str, Any]) -> tuple[str | None, str | None, list[tuple[str, str]]]:
            target = str(row["target_chembl_id"])
            context = str(row["context_smiles"])
            replacement = str(row["undirected_replacement"])
            sequence_hash = str(row["sequence_sha256"])
            entities: list[tuple[str, str]] = []
            if split_id == "target_holdout":
                return group_partition.get(target), target, [("target_chembl_id", target)]
            if split_id == "context_holdout":
                return group_partition.get(context), context, [("context_smiles", context)]
            if split_id == "replacement_cold":
                return group_partition.get(replacement), replacement, [("undirected_replacement", replacement)]
            if split_id == "sequence_cluster_holdout":
                cluster = sequence_clusters.get(sequence_hash)
                return group_partition.get(cluster) if cluster else None, cluster, [("sequence_cluster", str(cluster))]
            if split_id == "compound_disjoint":
                source = str(row["source_molecule_id"])
                destination = str(row["destination_molecule_id"])
                values = [("molecule_id", source), ("molecule_id", destination)]
            elif split_id == "scaffold_disjoint":
                source = str(row["source_scaffold"])
                destination = str(row["destination_scaffold"])
                values = [("scaffold", source), ("scaffold", destination)]
            elif split_id == "double_cold_target_replacement":
                values = [("target_chembl_id", target), ("undirected_replacement", replacement)]
            elif split_id == "double_cold_sequence_scaffold":
                cluster = sequence_clusters.get(sequence_hash)
                values = [
                    ("sequence_cluster", str(cluster)),
                    ("scaffold_component", scaffold_components.get(str(row["source_scaffold"]), "")),
                    ("scaffold_component", scaffold_components.get(str(row["destination_scaffold"]), "")),
                ]
            else:
                return None, None, []
            partitions = {entity_partition.get(value) for value in values}
            partitions.discard(None)
            partition = next(iter(partitions)) if len(partitions) == 1 else None
            groups = {entity_group.get(value) for value in values}
            groups.discard(None)
            group = next(iter(groups)) if len(groups) == 1 else None
            return partition, group, values

        parquet = pq.ParquetFile(dataset_path)
        for batch in parquet.iter_batches(batch_size=batch_rows, columns=sorted(columns)):
            for row in batch.to_pylist():
                input_rows += 1
                replacement = _canonical_replacement(
                    row["source_fragment"], row["destination_fragment"]
                )
                if str(row["undirected_replacement"]) != replacement:
                    canonical_errors.append(
                        f"row {row['model_row_id']} 的 undirected_replacement 非方向无关规范值"
                    )
                expected_key = _directionless_key(row, replacement)
                if str(row["directionless_pair_key"]) != expected_key:
                    canonical_errors.append(
                        f"row {row['model_row_id']} 的 directionless_pair_key 重算不一致"
                    )
                partition, group, entities = resolve(row)
                if partition not in PARTITIONS:
                    candidate_partitions = {
                        entity_partition.get(entity)
                        for entity in entities
                        if entity_partition.get(entity) is not None
                    }
                    if len(candidate_partitions) > 1:
                        entity_crossings.append(
                            f"row {row['model_row_id']} 连接了多个分区实体：{sorted(candidate_partitions)}"
                        )
                    row_errors.append(f"row {row['model_row_id']} 无法唯一映射到合法分区")
                    continue
                partition_rows[partition] += 1
                if group is not None:
                    group_rows[group] += 1
                for entity in entities:
                    previous = entity_partitions_seen.setdefault(entity, partition)
                    if previous != partition:
                        entity_crossings.append(
                            f"实体 {entity!r} 同时出现在 {previous} 与 {partition}"
                        )
                pending_reverse.append((expected_key, partition))
                if len(pending_reverse) >= batch_rows:
                    connection.executemany(
                        "INSERT INTO reverse_pairs(pair_key, partition) VALUES (?, ?) "
                        "ON CONFLICT(pair_key) DO UPDATE SET conflicted=1 "
                        "WHERE reverse_pairs.partition <> excluded.partition",
                        pending_reverse,
                    )
                    pending_reverse.clear()
        if pending_reverse:
            connection.executemany(
                "INSERT INTO reverse_pairs(pair_key, partition) VALUES (?, ?) "
                "ON CONFLICT(pair_key) DO UPDATE SET conflicted=1 "
                "WHERE reverse_pairs.partition <> excluded.partition",
                pending_reverse,
            )
        reverse_conflict_count = int(
            connection.execute("SELECT COUNT(*) FROM reverse_pairs WHERE conflicted=1").fetchone()[0]
        )
        connection.close()

    recomputed_rows = {name: partition_rows[name] for name in PARTITIONS}
    expected_rows = {name: int(manifest["partition_rows"][name]) for name in PARTITIONS}
    union_ok = input_rows == int(manifest["input_rows"]) == sum(recomputed_rows.values())
    exclusive_ok = not row_errors and recomputed_rows == expected_rows
    _check(
        checks,
        "row_partition_union",
        union_ok,
        "每一冻结数据行均进入分区并集，且并集行数等于数据集与 manifest 总行数"
        if union_ok
        else "分区并集不完整或总行数与冻结数据/manifest 不一致",
        dataset_rows=input_rows,
        manifest_input_rows=int(manifest["input_rows"]),
        recomputed_partition_union_rows=sum(recomputed_rows.values()),
    )
    _check(
        checks,
        "row_partition_exclusivity",
        exclusive_ok,
        "每行由独立映射恰好解析到一个合法分区，且分区行数合同一致"
        if exclusive_ok
        else "至少一行无法唯一解析，或重算分区行数与 manifest 不一致",
        errors=row_errors[:50],
        recomputed=recomputed_rows,
        expected=expected_rows,
    )
    _check(
        checks,
        "entity_zero_overlap",
        not entity_crossings and not entity_errors,
        "按 split 的冻结实体键重算，train/validation/test 实体零交叉"
        if not entity_crossings and not entity_errors
        else "发现实体跨分区或 entity mapping 自身冲突",
        required_entities=manifest.get("required_zero_overlap", []),
        crossing_count=len(entity_crossings),
        examples=entity_crossings[:50],
    )
    _check(
        checks,
        "reverse_replacement_colocation",
        not canonical_errors and reverse_conflict_count == 0,
        "逐行重算方向无关 replacement/pair key，所有正反向 pair 均位于同一分区"
        if not canonical_errors and reverse_conflict_count == 0
        else "方向无关键不规范，或同一正反向 pair 跨分区",
        canonical_error_count=len(canonical_errors),
        reverse_pair_partition_conflicts=reverse_conflict_count,
        examples=canonical_errors[:50],
    )
    row_count_mismatches = {
        group: {"observed": count, "expected": None}
        for group, count in group_rows.items()
        if group not in group_partition
    }
    assignment_table = pq.read_table(
        assignment_path, columns=["group_key", "row_count"]
    ).to_pylist()
    expected_group_rows = {str(row["group_key"]): int(row["row_count"]) for row in assignment_table}
    for group in set(expected_group_rows) | set(group_rows):
        if expected_group_rows.get(group) != group_rows.get(group, 0):
            row_count_mismatches[group] = {
                "observed": group_rows.get(group, 0),
                "expected": expected_group_rows.get(group),
            }
    _check(
        checks,
        "group_row_count_recomputation",
        not row_count_mismatches,
        "逐组行数从冻结数据重算后与 assignment 完全一致"
        if not row_count_mismatches
        else "至少一个 group 的重算行数与 assignment 不一致",
        mismatch_count=len(row_count_mismatches),
        examples=dict(list(row_count_mismatches.items())[:50]),
    )

    cache_summary: dict[str, Any] | None = None
    if cache_directory is not None:
        cache_summary = _audit_cache(
            Path(cache_directory).resolve(),
            split_manifest_path,
            dataset_sha256,
            recomputed_rows,
            checks,
        )
    passed = all(item["status"] == "passed" for item in checks)
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "status": "passed" if passed else "failed_closed",
        "summary_zh": "独立重算审计全部通过" if passed else "独立重算发现合同违例，必须停止训练、评估或发布",
        "independence_statement_zh": (
            "未调用 split 生成器或训练 PartitionResolver，未采信 manifest 中的 leakage_audit 自报结论。"
        ),
        "dataset": {
            "path": str(dataset_path),
            "sha256": dataset_sha256,
            "rows": input_rows,
        },
        "split": {
            "id": split_id,
            "manifest_path": str(split_manifest_path),
            "manifest_sha256": _sha256_file(split_manifest_path),
            "partition_rows_recomputed": recomputed_rows,
        },
        "cache": cache_summary,
        "checks": checks,
        "failed_check_ids": [item["id"] for item in checks if item["status"] != "passed"],
    }


def render_audit_report_zh(report: Mapping[str, Any]) -> str:
    """将 machine report 渲染为简洁的中文审计报告。"""
    status = "通过" if report["status"] == "passed" else "失败关闭"
    rows = report["split"]["partition_rows_recomputed"]
    lines = [
        "# 模型数据切分独立审计报告",
        "",
        f"- 总体结论：**{status}**",
        f"- Split：`{report['split']['id']}`",
        f"- 冻结数据行数：{report['dataset']['rows']:,}",
        f"- 重算分区：train {rows['train']:,} / validation {rows['validation']:,} / test {rows['test']:,}",
        f"- 独立性声明：{report['independence_statement_zh']}",
        "",
        "## 检查项",
        "",
        "| 检查 ID | 结果 | 独立证据 |",
        "|---|---:|---|",
    ]
    for item in report["checks"]:
        item_status = "通过" if item["status"] == "passed" else "失败"
        evidence = str(item["evidence_zh"]).replace("|", "\\|")
        lines.append(f"| `{item['id']}` | {item_status} | {evidence} |")
    if report["failed_check_ids"]:
        lines.extend(
            [
                "",
                "## 失败关闭说明",
                "",
                "以下合同未通过："
                + "、".join(f"`{value}`" for value in report["failed_check_ids"])
                + "。在修复并重新审计前，不得继续训练、测试集评估或模型发布。",
            ]
        )
    return "\n".join(lines) + "\n"


def write_audit_outputs(
    report: Mapping[str, Any], json_path: str | Path, markdown_path: str | Path
) -> None:
    json_path, markdown_path = Path(json_path), Path(markdown_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_audit_report_zh(report), encoding="utf-8")


def assert_audit_passed(report: Mapping[str, Any]) -> None:
    if report.get("status") != "passed":
        failed = ", ".join(report.get("failed_check_ids", []))
        raise RuntimeError(f"独立 split/leakage 审计失败关闭：{failed}")


__all__ = [
    "assert_audit_passed",
    "audit_model_split",
    "render_audit_report_zh",
    "write_audit_outputs",
]
