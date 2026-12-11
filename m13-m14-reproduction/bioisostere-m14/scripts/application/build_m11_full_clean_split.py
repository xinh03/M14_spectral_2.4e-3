#!/usr/bin/env python3
"""从完整 M7 evidence universe 构建 M10 规则清洗的 M11 train/validation/test。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors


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
ALLOWED_TIERS = {"Tier1_internal", "Tier2_local_not_Tier1"}
CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
METAL_ATOMIC_NUMBERS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55, 56,
    57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92,
}


def digest(parts: list[str]) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def visible_key(columns: dict[str, list[Any]], index: int) -> str:
    return digest([str(columns[name][index]) for name in VISIBLE_KEY_COLUMNS])


def normalized_sequence(value: Any) -> str:
    return "".join(str(value).upper().split())


def valid_protein(sequence: str, expected_sha256: str) -> bool:
    noncanonical = sum(value not in CANONICAL_AA for value in sequence)
    return bool(
        50 <= len(sequence) <= 5000
        and hashlib.sha256(sequence.encode("ascii")).hexdigest() == expected_sha256
        and noncanonical / max(1, len(sequence)) <= 0.05
    )


def valid_molecule(smiles: str) -> bool:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return False
    atoms = list(molecule.GetAtoms())
    return bool(
        len(Chem.GetMolFrags(molecule)) == 1
        and 5 <= molecule.GetNumHeavyAtoms() <= 80
        and Descriptors.MolWt(molecule) <= 1000
        and not any(atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS for atom in atoms)
        and not any(atom.GetAtomicNum() == 0 for atom in atoms)
        and not any(atom.GetIsotope() != 0 for atom in atoms)
    )


def unstable_label(columns: dict[str, list[Any]], index: int) -> bool:
    delta_std = columns["delta_std"][index]
    max_mad_a = columns["max_mad_a"][index]
    max_mad_b = columns["max_mad_b"][index]
    return bool(
        columns["raw_sign_conflict"][index]
        or (delta_std is not None and math.isfinite(float(delta_std)) and float(delta_std) > 1.0)
        or max(float(max_mad_a or 0.0), float(max_mad_b or 0.0)) > 1.0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/processed/application/m7/quality_dataset/evidence_units.parquet"),
    )
    parser.add_argument(
        "--training-anchor",
        type=Path,
        default=Path("data/processed/application/m7/support_sets/S300k.parquet"),
        help="其全部模型可见输入组强制进入 train，防止 warm-start 泄漏到新 validation/test",
    )
    parser.add_argument(
        "--warm-start-source-train",
        type=Path,
        default=Path("data/processed/application/m10/cleaning_v1/iid_train_clean.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/application/m11/full_clean_iid"),
    )
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--batch-rows", type=int, default=50_000)
    args = parser.parse_args()
    if not 0 < args.validation_ratio < 0.5 or not 0 < args.test_ratio < 0.5:
        raise ValueError("validation/test ratio 必须位于 (0,0.5)")
    if args.validation_ratio + args.test_ratio >= 0.5:
        raise ValueError("validation+test ratio 必须小于 0.5")

    source = args.source.resolve()
    anchor = args.training_anchor.resolve()
    warm_source = args.warm_start_source_train.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    anchor_table = pq.read_table(anchor, columns=list(VISIBLE_KEY_COLUMNS))
    anchor_columns = {name: anchor_table[name].to_pylist() for name in VISIBLE_KEY_COLUMNS}
    anchor_groups = {
        visible_key(anchor_columns, index) for index in range(anchor_table.num_rows)
    }
    warm_ids = set(
        map(str, pq.read_table(warm_source, columns=["evidence_id"])["evidence_id"].to_pylist())
    )

    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    paths = {
        "train_clean": output / "train_clean.parquet",
        "validation": output / "validation.parquet",
        "test": output / "test.parquet",
    }
    writers = {
        name: pq.ParquetWriter(path, schema, compression="zstd") for name, path in paths.items()
    }
    counts = Counter()
    class_counts = {name: Counter() for name in paths}
    endpoint_counts = {name: Counter() for name in paths}
    tier_counts = {name: Counter() for name in paths}
    group_sets = {name: set() for name in paths}
    evidence_sets = {name: set() for name in paths}
    molecule_validity: dict[str, bool] = {}
    protein_validity: dict[str, bool] = {}
    retained_sequences: set[str] = set()
    retained_molecules: set[str] = set()

    try:
        for batch in parquet.iter_batches(batch_size=args.batch_rows):
            columns = {name: batch.column(index).to_pylist() for index, name in enumerate(schema.names)}
            selected = {name: [] for name in paths}
            for index in range(batch.num_rows):
                counts["source_rows"] += 1
                tier = str(columns["quality_tier"][index])
                if tier not in ALLOWED_TIERS:
                    counts["excluded_quality_tier"] += 1
                    continue
                if bool(columns["strong_direction_conflict"][index]):
                    counts["excluded_strong_direction_conflict"] += 1
                    continue
                counts["eligible_quality_rows"] += 1

                sequence_sha = str(columns["sequence_sha256"][index])
                if sequence_sha not in protein_validity:
                    protein_validity[sequence_sha] = valid_protein(
                        normalized_sequence(columns["protein_sequence"][index]), sequence_sha
                    )
                if not protein_validity[sequence_sha]:
                    counts["excluded_hard_invalid_protein"] += 1
                    continue

                left = str(columns["molecule_a_smiles"][index])
                right = str(columns["molecule_b_smiles"][index])
                for value in (left, right):
                    if value not in molecule_validity:
                        molecule_validity[value] = valid_molecule(value)
                if not molecule_validity[left] or not molecule_validity[right]:
                    counts["excluded_hard_invalid_molecule"] += 1
                    continue
                if unstable_label(columns, index):
                    counts["excluded_regression_instability"] += 1
                    continue

                key = visible_key(columns, index)
                if key in anchor_groups:
                    partition = "train_clean"
                    counts["anchor_rows_forced_train"] += 1
                else:
                    stratum = [
                        tier,
                        str(columns["standard_type"][index]).upper(),
                        str(columns["activity_four_class"][index]),
                    ]
                    score = int(
                        digest(["m11-full", str(args.seed), *stratum, key])[:16], 16
                    ) / 2**64
                    if score < args.test_ratio:
                        partition = "test"
                    elif score < args.test_ratio + args.validation_ratio:
                        partition = "validation"
                    else:
                        partition = "train_clean"
                selected[partition].append(index)
                evidence_id = str(columns["evidence_id"][index])
                evidence_sets[partition].add(evidence_id)
                group_sets[partition].add(key)
                class_counts[partition][str(columns["activity_four_class"][index])] += 1
                endpoint_counts[partition][str(columns["standard_type"][index]).upper()] += 1
                tier_counts[partition][tier] += 1
                retained_sequences.add(sequence_sha)
                retained_molecules.update((left, right))
                counts[f"retained_{partition}"] += 1
            for partition, indices in selected.items():
                if indices:
                    writers[partition].write_table(
                        pa.Table.from_batches([batch]).take(pa.array(indices, type=pa.int64()))
                    )
    finally:
        for writer in writers.values():
            writer.close()

    overlaps: dict[str, dict[str, int]] = {}
    names = list(paths)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlaps[f"{left}__{right}"] = {
                "evidence_id": len(evidence_sets[left] & evidence_sets[right]),
                "model_visible_group": len(group_sets[left] & group_sets[right]),
            }
    if any(value for pair in overlaps.values() for value in pair.values()):
        raise RuntimeError(f"新划分存在泄漏：{overlaps}")
    if not warm_ids <= evidence_sets["train_clean"]:
        raise RuntimeError(
            f"warm-start source 有 {len(warm_ids - evidence_sets['train_clean'])} 条未进入新 train"
        )

    artifacts = {}
    for name, path in paths.items():
        rows = pq.ParquetFile(path).metadata.num_rows
        artifacts[name] = {
            "path": str(path),
            "rows": rows,
            "model_visible_groups": len(group_sets[name]),
            "sha256": sha256_file(path),
            "class_counts": dict(sorted(class_counts[name].items())),
            "endpoint_counts": dict(sorted(endpoint_counts[name].items())),
            "tier_counts": dict(sorted(tier_counts[name].items())),
        }

    manifest = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "protocol": "full_eligible_evidence_m10_fixed_cleaning_group_isolated_train_validation_test",
        "seed": args.seed,
        "source": {
            "path": str(source),
            "rows": parquet.metadata.num_rows,
            "sha256": sha256_file(source),
        },
        "eligibility": {
            "quality_tier": sorted(ALLOWED_TIERS),
            "strong_direction_conflict": False,
            "hard_invalid_protein": "length outside [50,5000], SHA mismatch, >5% noncanonical",
            "hard_invalid_molecule": "RDKit invalid, multicomponent, heavy atoms outside [5,80], MW>1000, metal/dummy/isotope",
            "regression_instability": "raw_sign_conflict OR delta_std>1 OR max endpoint MAD>1",
            "classification_mask_only": "four_class_conflict OR exact delta=0",
        },
        "partitioning": {
            "unit": "model_visible_input_group",
            "visible_key_columns": list(VISIBLE_KEY_COLUMNS),
            "stratification": ["quality_tier", "standard_type", "activity_four_class"],
            "non_anchor_target_ratios": {
                "train_clean": 1 - args.validation_ratio - args.test_ratio,
                "validation": args.validation_ratio,
                "test": args.test_ratio,
            },
            "training_anchor": {
                "path": str(anchor),
                "rows": anchor_table.num_rows,
                "groups": len(anchor_groups),
                "sha256": sha256_file(anchor),
                "rule": "all anchor-visible groups forced into train",
            },
        },
        "warm_start_source_train": {
            "path": str(warm_source),
            "rows": len(warm_ids),
            "sha256": sha256_file(warm_source),
            "is_subset_of_train": True,
        },
        "counts": dict(sorted(counts.items())),
        "unique_retained_sequences": len(retained_sequences),
        "unique_retained_molecules": len(retained_molecules),
        "artifacts": artifacts,
        "overlap_audit": overlaps,
        "selection_contract_zh": {
            "train_clean": "仅该分区参与梯度更新；包含全部旧 S300k 可见输入组",
            "validation": "仅用于早停和最佳 epoch 选择；不用于梯度更新",
            "test": "训练与最佳 epoch 冻结后仅评价一次；禁止参与早停、阈值或超参数选择",
            "blindness_limit": "历史数据曾被开发期聚合查看，因此是严格流程隔离测试，不宣称外部 pristine blind test",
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
