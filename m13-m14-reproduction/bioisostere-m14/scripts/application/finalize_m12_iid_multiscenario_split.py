#!/usr/bin/env python3
"""对已写出的 M12 分区执行独立统计、泄露审计并冻结 manifest。"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from build_m12_iid_multiscenario_split import (
    CLASS_ORDER,
    SCENE_ZH,
    VISIBLE_KEY_COLUMNS,
    canonical_visible_hash,
    endpoint_nodes,
    flatten_lists,
    interpretation,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


STAT_COLUMNS = (
    "evidence_id",
    "target_chembl_id",
    "sequence_cluster",
    "sequence_sha256",
    "standard_type",
    "molecule_a_smiles",
    "molecule_b_smiles",
    "context_smiles",
    "fragment_a",
    "fragment_b",
    "scaffold_a",
    "scaffold_b",
    "undirected_replacement",
    "assay_ids",
    "quality_tier",
    "activity_four_class",
    "delta_pactivity",
    "four_class_conflict",
)
SCENES = tuple(name for name in SCENE_ZH if name != "other_mixed")


def read_frame(path: Path, partition: str) -> pd.DataFrame:
    frame = pq.read_table(path, columns=list(STAT_COLUMNS)).to_pandas()
    frame["partition"] = partition
    return frame


def stats(frame: pd.DataFrame) -> dict[str, Any]:
    molecules = set(frame["molecule_a_smiles"].astype(str)) | set(frame["molecule_b_smiles"].astype(str))
    scaffolds = set(frame["scaffold_a"].astype(str)) | set(frame["scaffold_b"].astype(str))
    classes = frame["activity_four_class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    delta = frame["delta_pactivity"].to_numpy(float)
    return {
        "rows": len(frame),
        "classification_valid_rows": int(
            ((~frame["four_class_conflict"].astype(bool)) & frame["delta_pactivity"].ne(0)).sum()
        ),
        "quality_tier": {
            str(key): int(value) for key, value in frame["quality_tier"].value_counts().sort_index().items()
        },
        "endpoint": {
            str(key).upper(): int(value)
            for key, value in frame["standard_type"].str.upper().value_counts().sort_index().items()
        },
        "four_class": {str(key): int(value) for key, value in classes.items()},
        "delta": {
            "mean": float(np.mean(delta)),
            "std": float(np.std(delta)),
            "minimum": float(np.min(delta)),
            "q01": float(np.quantile(delta, 0.01)),
            "q25": float(np.quantile(delta, 0.25)),
            "median": float(np.median(delta)),
            "q75": float(np.quantile(delta, 0.75)),
            "q99": float(np.quantile(delta, 0.99)),
            "maximum": float(np.max(delta)),
            "exact_zero": int(np.sum(delta == 0)),
        },
        "unique": {
            "targets": int(frame["target_chembl_id"].nunique()),
            "sequences": int(frame["sequence_sha256"].nunique()),
            "sequence_clusters": int(frame["sequence_cluster"].nunique()),
            "molecules": len(molecules),
            "scaffolds": len(scaffolds),
            "contexts": int(frame["context_smiles"].nunique()),
            "replacements": int(frame["undirected_replacement"].nunique()),
            "assays": len(flatten_lists(frame["assay_ids"])),
        },
    }


def proportions(frame: pd.DataFrame, column: str) -> dict[str, float]:
    values = frame[column].astype(str).value_counts(normalize=True).sort_index()
    return {str(key): float(value) for key, value in values.items()}


def divergence(left: dict[str, float], right: dict[str, float]) -> tuple[float, float]:
    keys = sorted(set(left) | set(right))
    p = np.asarray([left.get(key, 0.0) for key in keys])
    q = np.asarray([right.get(key, 0.0) for key in keys])
    return (
        float(jensenshannon(p, q, base=2.0) ** 2),
        float(max(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)),
    )


def file_artifact(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "sha256": sha256_file(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/processed/application/m12/iid_dev_multiscenario_test"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("data/processed/application/m11/full_clean_iid/manifest.json"),
    )
    parser.add_argument(
        "--training-anchor",
        type=Path,
        default=Path("data/processed/application/m7/support_sets/S300k.parquet"),
    )
    parser.add_argument(
        "--m10-train",
        type=Path,
        default=Path("data/processed/application/m10/cleaning_v1/iid_train_clean.parquet"),
    )
    parser.add_argument(
        "--current-m11-train",
        type=Path,
        default=Path("data/processed/application/m11/full_clean_iid/train_clean.parquet"),
    )
    parser.add_argument("--seed", type=int, default=20260803)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = {
        "train_clean": root / "train_clean.parquet",
        "validation": root / "validation.parquet",
        "test": root / "test.parquet",
    }
    frames = {name: read_frame(path, name) for name, path in paths.items()}
    train = frames["train_clean"]
    validation = frames["validation"]
    test = frames["test"]
    all_frame = pd.concat(frames.values(), ignore_index=True)
    if len(all_frame) != 1_145_650 or all_frame["evidence_id"].duplicated().any():
        raise RuntimeError("M12 分区并集不是固定的 1,145,650 条唯一 evidence")

    expected_rows = {"train_clean": 933_645, "validation": 84_802, "test": 127_203}
    observed_rows = {name: len(frame) for name, frame in frames.items()}
    if observed_rows != expected_rows:
        raise RuntimeError(f"分区行数不符合 75/10/15 非 anchor 合同：{observed_rows}")

    membership_path = root / "test_scenario_membership.parquet"
    membership = pq.read_table(membership_path).to_pandas()
    if len(membership) != len(test) or set(membership["evidence_id"]) != set(test["evidence_id"]):
        raise RuntimeError("测试场景成员表未一对一覆盖 test")
    test_with_scenes = test.merge(membership, on="evidence_id", how="left", validate="one_to_one")

    partition_statistics = {name: stats(frame) for name, frame in frames.items()}
    scenario_statistics: dict[str, Any] = {}
    scenario_rows = []
    for scene in SCENES:
        scene_frame = test_with_scenes.loc[test_with_scenes[scene].astype(bool), list(STAT_COLUMNS)]
        observed = stats(scene_frame)
        observed["interpretation"] = interpretation(observed["rows"], observed["four_class"])
        scenario_statistics[scene] = observed
        scenario_rows.append(
            {
                "scene": scene,
                "scene_zh": SCENE_ZH[scene],
                "rows": observed["rows"],
                "classification_valid_rows": observed["classification_valid_rows"],
                "interpretation": observed["interpretation"],
                "unique_targets": observed["unique"]["targets"],
                "unique_sequences": observed["unique"]["sequences"],
                "unique_sequence_clusters": observed["unique"]["sequence_clusters"],
                "unique_molecules": observed["unique"]["molecules"],
                "unique_contexts": observed["unique"]["contexts"],
                "unique_replacements": observed["unique"]["replacements"],
                "unique_assays": observed["unique"]["assays"],
                "tier1": observed["quality_tier"].get("Tier1_internal", 0),
                "kd": observed["endpoint"].get("KD", 0),
                **{name: observed["four_class"].get(name, 0) for name in CLASS_ORDER},
            }
        )
    scenario_table = pd.DataFrame(scenario_rows)
    scenario_table.to_csv(root / "test_scenario_statistics.csv", index=False, encoding="utf-8-sig")

    partition_rows = []
    for name, observed in partition_statistics.items():
        partition_rows.append(
            {
                "partition": name,
                "rows": observed["rows"],
                "classification_valid_rows": observed["classification_valid_rows"],
                "delta_mean": observed["delta"]["mean"],
                "delta_std": observed["delta"]["std"],
                "tier1": observed["quality_tier"].get("Tier1_internal", 0),
                "tier2": observed["quality_tier"].get("Tier2_local_not_Tier1", 0),
                "ki": observed["endpoint"].get("KI", 0),
                "kd": observed["endpoint"].get("KD", 0),
                **{class_name: observed["four_class"].get(class_name, 0) for class_name in CLASS_ORDER},
            }
        )
    pd.DataFrame(partition_rows).to_csv(root / "partition_statistics.csv", index=False, encoding="utf-8-sig")

    overlap = pd.DataFrame(index=SCENES, columns=SCENES, dtype=int)
    for left in SCENES:
        for right in SCENES:
            overlap.loc[left, right] = int(
                (test_with_scenes[left].astype(bool) & test_with_scenes[right].astype(bool)).sum()
            )
    overlap = overlap.astype(int)
    overlap.to_csv(root / "test_scenario_overlap_matrix.csv", encoding="utf-8-sig")

    # 训练/验证 IID 评估：既报告完整 train，也报告排除强制 anchor 后的 non-anchor train。
    anchor = pq.read_table(args.training_anchor.resolve(), columns=list(VISIBLE_KEY_COLUMNS)).to_pandas()
    anchor_hashes = set(canonical_visible_hash(anchor).tolist())
    train_hashes = canonical_visible_hash(train)
    validation_hashes = canonical_visible_hash(validation)
    test_hashes = canonical_visible_hash(test)
    train_anchor = np.fromiter((value in anchor_hashes for value in train_hashes), dtype=bool)
    iid_fit: dict[str, Any] = {}
    for name, left in (
        ("full_train_vs_validation", train),
        ("non_anchor_train_vs_validation", train.loc[~train_anchor]),
    ):
        categorical = {}
        for column in ("quality_tier", "standard_type", "activity_four_class"):
            p = proportions(left, column)
            q = proportions(validation, column)
            jsd, maximum_difference = divergence(p, q)
            categorical[column] = {
                "train": p,
                "validation": q,
                "jensen_shannon_divergence": jsd,
                "maximum_absolute_proportion_difference": maximum_difference,
            }
        left_delta = left["delta_pactivity"].to_numpy(float)
        validation_delta = validation["delta_pactivity"].to_numpy(float)
        pooled_std = math.sqrt((left_delta.var() + validation_delta.var()) / 2)
        iid_fit[name] = {
            "rows": {"train": len(left), "validation": len(validation)},
            "categorical": categorical,
            "delta": {
                "train_mean": float(left_delta.mean()),
                "validation_mean": float(validation_delta.mean()),
                "train_std": float(left_delta.std()),
                "validation_std": float(validation_delta.std()),
                "standardized_mean_difference": float(
                    (validation_delta.mean() - left_delta.mean()) / pooled_std
                ),
                "ks_statistic": float(ks_2samp(left_delta, validation_delta).statistic),
            },
        }

    ids = {name: set(frame["evidence_id"].astype(str)) for name, frame in frames.items()}
    hashes = {
        "train_clean": set(train_hashes.tolist()),
        "validation": set(validation_hashes.tolist()),
        "test": set(test_hashes.tolist()),
    }
    overlap_audit = {}
    for left, right in (("train_clean", "validation"), ("train_clean", "test"), ("validation", "test")):
        overlap_audit[f"{left}__{right}"] = {
            "evidence_id": len(ids[left] & ids[right]),
            "canonical_model_visible_group_including_reverse": len(hashes[left] & hashes[right]),
        }
    if any(value for pair in overlap_audit.values() for value in pair.values()):
        raise RuntimeError(f"硬泄露审计失败：{overlap_audit}")
    anchor_audit = {
        "anchor_rows_in_train": int(train_anchor.sum()),
        "anchor_visible_groups_in_validation": len(anchor_hashes & hashes["validation"]),
        "anchor_visible_groups_in_test": len(anchor_hashes & hashes["test"]),
    }
    if anchor_audit["anchor_visible_groups_in_validation"] or anchor_audit["anchor_visible_groups_in_test"]:
        raise RuntimeError(f"anchor 隔离失败：{anchor_audit}")

    development = pd.concat([train, validation], ignore_index=True)
    dev_endpoint_left, dev_endpoint_right = endpoint_nodes(development)
    dev_endpoint_nodes = set(dev_endpoint_left) | set(dev_endpoint_right)
    dev_scaffolds = set(development["scaffold_a"].astype(str)) | set(development["scaffold_b"].astype(str))
    dev_contexts = set(development["context_smiles"].astype(str))
    dev_replacements = set(development["undirected_replacement"].astype(str))
    dev_assays = flatten_lists(development["assay_ids"])
    dev_clusters = set(development["sequence_cluster"].astype(str))
    dev_molecules = set(development["molecule_a_smiles"].astype(str)) | set(
        development["molecule_b_smiles"].astype(str)
    )

    def scene_frame(scene: str) -> pd.DataFrame:
        return test_with_scenes.loc[test_with_scenes[scene].astype(bool)]

    endpoint_scene = scene_frame("endpoint_component_cold")
    endpoint_left, endpoint_right = endpoint_nodes(endpoint_scene)
    scaffold_scene = scene_frame("molecule_scaffold_cold")
    multi_scene = scene_frame("multi_axis_cold")
    multi_at_least_one_molecule_cold = (
        ~multi_scene["molecule_a_smiles"].astype(str).isin(dev_molecules)
        | ~multi_scene["molecule_b_smiles"].astype(str).isin(dev_molecules)
    )
    cold_audit = {
        "sequence_cluster_overlap_with_development": len(
            set(scene_frame("sequence_cluster_cold")["sequence_cluster"].astype(str)) & dev_clusters
        ),
        "endpoint_node_overlap_with_development": len(
            (set(endpoint_left) | set(endpoint_right)) & dev_endpoint_nodes
        ),
        "scaffold_overlap_with_development": len(
            (set(scaffold_scene["scaffold_a"].astype(str)) | set(scaffold_scene["scaffold_b"].astype(str)))
            & dev_scaffolds
        ),
        "context_overlap_with_development": len(
            set(scene_frame("context_cold")["context_smiles"].astype(str)) & dev_contexts
        ),
        "replacement_overlap_with_development": len(
            set(scene_frame("replacement_cold")["undirected_replacement"].astype(str))
            & dev_replacements
        ),
        "assay_overlap_with_development": len(
            flatten_lists(scene_frame("assay_cold")["assay_ids"]) & dev_assays
        ),
        "multi_axis_context_overlap_with_development": len(
            set(multi_scene["context_smiles"].astype(str)) & dev_contexts
        ),
        "multi_axis_replacement_overlap_with_development": len(
            set(multi_scene["undirected_replacement"].astype(str)) & dev_replacements
        ),
        "multi_axis_rows_without_cold_molecule": int((~multi_at_least_one_molecule_cold).sum()),
    }
    if any(cold_audit.values()):
        raise RuntimeError(f"冷启动隔离审计失败：{cold_audit}")

    # 核对独立场景 Parquet 与 membership 完全一致。
    scenario_artifacts = {}
    for scene in SCENES:
        path = root / "test_scenarios" / f"{scene}.parquet"
        artifact = file_artifact(path)
        expected_ids = set(scene_frame(scene)["evidence_id"].astype(str))
        actual_ids = set(
            map(str, pq.read_table(path, columns=["evidence_id"])["evidence_id"].to_pylist())
        )
        if expected_ids != actual_ids:
            raise RuntimeError(f"场景文件与 membership 不一致：{scene}")
        scenario_artifacts[scene] = artifact
    primary_counts = {
        str(key): int(value)
        for key, value in membership["primary_scene"].value_counts().sort_index().items()
    }
    if sum(primary_counts.values()) != len(test):
        raise RuntimeError("互斥 primary_scene 未完整覆盖 test")

    test_evidence_ids = set(test["evidence_id"].astype(str))
    warm_start_audit = {}
    for name, path, allowed in (
        ("m10_clean_train", args.m10_train.resolve(), True),
        ("current_m11_train", args.current_m11_train.resolve(), False),
    ):
        source_ids = set(
            map(
                str,
                pq.read_table(path, columns=["evidence_id"])["evidence_id"].to_pylist(),
            )
        )
        overlap_rows = len(source_ids & test_evidence_ids)
        warm_start_audit[name] = {
            "path": str(path),
            "rows": len(source_ids),
            "sha256": sha256_file(path),
            "m12_test_evidence_overlap": overlap_rows,
            "allowed_for_m12_initialization": bool(allowed and overlap_rows == 0),
        }
    if warm_start_audit["m10_clean_train"]["m12_test_evidence_overlap"] != 0:
        raise RuntimeError("M10 初始化训练证据与 M12 test 有交集")
    if warm_start_audit["current_m11_train"]["m12_test_evidence_overlap"] == 0:
        raise RuntimeError("预期当前 M11 对 M12 test 已污染，但审计未检出；拒绝静默改变生命周期结论")

    artifacts = {name: file_artifact(path) for name, path in paths.items()}
    artifacts["test_scenario_membership"] = file_artifact(membership_path)
    source_manifest_path = args.source_manifest.resolve()
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    construction_record_path = root / "construction_record.json"
    if not construction_record_path.exists():
        construction_scene_counts = {
            str(key): int(value)
            for key, value in membership["construction_scene"].value_counts().sort_index().items()
        }
        atomic_write_json(
            construction_record_path,
            {
                "schema_version": "1.0.0",
                "created_utc": utc_now(),
                "seed": args.seed,
                "source_manifest": str(source_manifest_path),
                "source_manifest_sha256": sha256_file(source_manifest_path),
                "non_anchor_ratios": {
                    "train_clean": 0.75,
                    "validation": 0.10,
                    "test": 0.15,
                },
                "rows": observed_rows,
                "construction_scene_counts": construction_scene_counts,
                "membership": {
                    "path": str(membership_path),
                    "rows": len(membership),
                    "sha256": sha256_file(membership_path),
                },
                "note": "由独立 finalizer 根据冻结分区与 membership 恢复的构建摘要",
            },
        )
    manifest = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "protocol": "m12_iid_development_multiscenario_group_isolated_test",
        "seed": args.seed,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "scipy": scipy.__version__,
        },
        "source_clean_universe": {
            "manifest": str(source_manifest_path),
            "manifest_sha256": sha256_file(source_manifest_path),
            "rows": len(all_frame),
            "cleaning_rules_inherited_unchanged": True,
            "source_artifacts": source_manifest["artifacts"],
        },
        "partition_contract": {
            "non_anchor_ratios": {"train_clean": 0.75, "validation": 0.10, "test": 0.15},
            "anchor_rows_forced_train": anchor_audit["anchor_rows_in_train"],
            "train_validation": "先隔离测试场景；剩余非 anchor 按质量层、Ki/Kd、四分类做稳定 IID 哈希",
            "validation_use": "只用于早停、checkpoint 选择、概率校准和拟合程度监控",
            "strict_cold_reference": "union(train, validation)",
            "iid_seen_reference": "train only",
            "test_enrichment": "Tier1>=3500、Kd>=10000；因此 test 是能力富集集合，不代表生产先验",
        },
        "scene_definitions": {
            "iid_seen_node_edge": "两端 sequence-endpoint-molecule 节点、序列簇、分子、context、replacement 均在 train 已见，完整输入边未见",
            "sequence_cluster_cold": "完整 sequence cluster 不在 train 或 validation",
            "endpoint_component_cold": "sequence-endpoint-molecule 图连通分量整体与 train/validation 隔离",
            "molecule_scaffold_cold": "scaffold 图连通分量整体与 train/validation 隔离",
            "context_cold": "context_smiles 不在 train 或 validation",
            "replacement_cold": "undirected_replacement 不在 train 或 validation",
            "assay_cold": "assay 共现连通分量整体与 train/validation 隔离",
            "multi_axis_cold": "context 和 replacement 均冷，且至少一个分子不在 train 或 validation",
            "other_mixed": "仅用于互斥完整计数，不作单独强能力声明",
        },
        "partition_statistics": partition_statistics,
        "scenario_statistics": scenario_statistics,
        "primary_scene_counts": primary_counts,
        "scenario_overlap_matrix": overlap.astype(int).to_dict(),
        "iid_fit_comparison": iid_fit,
        "overlap_audit": overlap_audit,
        "anchor_audit": anchor_audit,
        "cold_isolation_audit": cold_audit,
        "warm_start_audit": warm_start_audit,
        "artifacts": artifacts,
        "construction_record": {
            "path": str(construction_record_path),
            "sha256": sha256_file(construction_record_path),
        },
        "scenario_artifacts": scenario_artifacts,
        "blindness_limit": "历史 M11 已查看母体标签统计；M12 是严格实体隔离的内部 benchmark，不宣称外部 pristine blind test",
        "warm_start_limit": "当前 M11 checkpoint 已见部分 M12 test，禁止初始化 M12；M10 clean checkpoint 的监督训练 evidence 与 M12 test 交集为0，可作为已审计初始化",
    }
    manifest_path = root / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "partitions": observed_rows,
                "scenes": {name: value["rows"] for name, value in scenario_statistics.items()},
                "overlap_audit": overlap_audit,
                "cold_audit": cold_audit,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
