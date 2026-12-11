#!/usr/bin/env python3
"""从冻结 S300k 构建同分布、模型输入组隔离的 M9 开发划分。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


VISIBLE_KEY_COLUMNS = (
    "sequence_sha256",
    "standard_type",
    "molecule_a_smiles",
    "molecule_b_smiles",
    "context_smiles",
    "fragment_a",
    "fragment_b",
)
PARTITIONS = ("iid_train", "iid_validation", "iid_calibration")


def digest(parts: list[str]) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/application/m7/support_sets/S300k.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/application/m9/iid_development"),
    )
    parser.add_argument("--seed", type=int, default=20260801)
    args = parser.parse_args()

    source = args.input.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(source)
    columns = {name: table[name].to_pylist() for name in table.column_names}
    missing = set(VISIBLE_KEY_COLUMNS) - set(columns)
    if missing:
        raise KeyError(f"缺少模型可见字段：{sorted(missing)}")

    group_rows: dict[str, list[int]] = defaultdict(list)
    group_strata: dict[str, Counter[tuple[str, str, str]]] = defaultdict(Counter)
    for index in range(table.num_rows):
        key = digest([str(columns[name][index]) for name in VISIBLE_KEY_COLUMNS])
        group_rows[key].append(index)
        stratum = (
            str(columns["quality_tier"][index]),
            str(columns["standard_type"][index]).upper(),
            str(columns["activity_four_class"][index]),
        )
        group_strata[key][stratum] += 1

    # 在质量层级×端点×四分类内部按组做确定性 hash 排序。模型完全可见输入
    # 相同的记录永不跨分区；每个层按组数近似 85%/10%/5% 分配。
    groups_by_stratum: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for key, counter in group_strata.items():
        groups_by_stratum[counter.most_common(1)[0][0]].append(key)

    group_partition: dict[str, str] = {}
    for stratum, keys in sorted(groups_by_stratum.items()):
        keys.sort(key=lambda key: digest(["m9-iid", str(args.seed), *stratum, key]))
        count = len(keys)
        validation_count = max(1, round(count * 0.10)) if count >= 20 else 0
        calibration_count = max(1, round(count * 0.05)) if count >= 20 else 0
        for position, key in enumerate(keys):
            if position < validation_count:
                partition = "iid_validation"
            elif position < validation_count + calibration_count:
                partition = "iid_calibration"
            else:
                partition = "iid_train"
            group_partition[key] = partition

    row_partition = [""] * table.num_rows
    for key, indices in group_rows.items():
        for index in indices:
            row_partition[index] = group_partition[key]

    artifacts = []
    id_sets: dict[str, set[str]] = {}
    key_sets: dict[str, set[str]] = {name: set() for name in PARTITIONS}
    for partition in PARTITIONS:
        indices = [index for index, value in enumerate(row_partition) if value == partition]
        subset = table.take(pa.array(indices, type=pa.int64()))
        path = output / f"{partition}.parquet"
        pq.write_table(subset, path, compression="zstd", row_group_size=50_000)
        ids = set(map(str, subset["evidence_id"].to_pylist()))
        id_sets[partition] = ids
        for index in indices:
            key_sets[partition].add(
                digest([str(columns[name][index]) for name in VISIBLE_KEY_COLUMNS])
            )
        artifacts.append(
            {
                "partition": partition,
                "rows": len(indices),
                "model_visible_groups": len(key_sets[partition]),
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )

    overlaps = {}
    for left_index, left in enumerate(PARTITIONS):
        for right in PARTITIONS[left_index + 1 :]:
            overlaps[f"{left}__{right}"] = {
                "evidence_id": len(id_sets[left] & id_sets[right]),
                "model_visible_group": len(key_sets[left] & key_sets[right]),
            }
    if any(value for pair in overlaps.values() for value in pair.values()):
        raise RuntimeError(f"IID 划分存在泄漏：{overlaps}")

    manifest = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "protocol_status": "development_only; capability_tests_frozen",
        "seed": args.seed,
        "source": str(source),
        "source_sha256": sha256_file(source),
        "source_rows": table.num_rows,
        "split_unit": "model_visible_input_group",
        "model_visible_key_columns": list(VISIBLE_KEY_COLUMNS),
        "stratification": ["quality_tier", "standard_type", "activity_four_class"],
        "target_ratios": {
            "iid_train": 0.85,
            "iid_validation": 0.10,
            "iid_calibration": 0.05,
        },
        "artifacts": artifacts,
        "overlap_audit": overlaps,
        "selection_contract_zh": {
            "iid_validation": "仅用于选 epoch、架构和超参数；不得用于最终能力结论",
            "iid_calibration": "模型与超参数冻结后，仅用于温度缩放/阈值校准",
            "old_inner_validation": "冻结为 sequence-cluster OOD 能力测试，不得再参与选择",
            "old_inner_calibration": "冻结为第二个 sequence-cluster OOD 能力测试，不再承担校准用途",
        },
    }
    manifest_path = output / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {**manifest, "manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path)},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
