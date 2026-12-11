#!/usr/bin/env python3
"""构建 M12：IID train/validation 与互补多场景测试集。"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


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
META_COLUMNS = (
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
    "undirected_scaffold_pair",
    "undirected_replacement",
    "assay_ids",
    "assay_chembl_ids",
    "lineage_a_sha256",
    "lineage_b_sha256",
    "quality_tier",
    "activity_four_class",
    "delta_pactivity",
    "four_class_conflict",
)
CLASS_ORDER = (
    "delta_lt_minus_1",
    "delta_minus_1_to_0",
    "delta_0_to_1",
    "delta_gt_1",
)
STRICT_SCENE_TARGETS = {
    "multi_axis_cold": 5_000,
    "sequence_cluster_cold": 12_000,
    "endpoint_component_cold": 17_000,
    "molecule_scaffold_cold": 12_000,
    "context_cold": 10_000,
    "replacement_cold": 10_000,
    "assay_cold": 6_000,
}
SCENE_ZH = {
    "iid_seen_node_edge": "IID／已见节点新边",
    "sequence_cluster_cold": "序列簇冷启动",
    "endpoint_component_cold": "端点连通分量冷启动",
    "molecule_scaffold_cold": "分子／骨架冷启动",
    "context_cold": "局部环境冷启动",
    "replacement_cold": "替换规则冷启动",
    "assay_cold": "Assay 冷启动",
    "multi_axis_cold": "context＋分子＋replacement 多轴冷启动",
    "other_mixed": "其他混合场景",
}
PRIMARY_PRIORITY = (
    "multi_axis_cold",
    "sequence_cluster_cold",
    "endpoint_component_cold",
    "molecule_scaffold_cold",
    "context_cold",
    "replacement_cold",
    "assay_cold",
    "iid_seen_node_edge",
)


def stable_digest(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()


def canonical_visible_hash(frame: pd.DataFrame) -> np.ndarray:
    result = np.empty(len(frame), dtype="S16")
    columns = [frame[name].astype(str).to_numpy() for name in VISIBLE_KEY_COLUMNS]
    for index, values in enumerate(zip(*columns)):
        sequence, endpoint, molecule_a, molecule_b, context, fragment_a, fragment_b = values
        left = (molecule_a, fragment_a)
        right = (molecule_b, fragment_b)
        first, second = sorted((left, right))
        payload = "\x1f".join(
            (sequence, endpoint.upper(), context, first[0], first[1], second[0], second[1])
        )
        result[index] = hashlib.blake2b(payload.encode("utf-8"), digest_size=16).digest()
    return result


class UnionFind:
    def __init__(self) -> None:
        self.index: dict[str, int] = {}
        self.parent: list[int] = []
        self.rank: list[int] = []

    def add(self, value: str) -> int:
        observed = self.index.get(value)
        if observed is not None:
            return observed
        observed = len(self.parent)
        self.index[value] = observed
        self.parent.append(observed)
        self.rank.append(0)
        return observed

    def find(self, value: int) -> int:
        parent = self.parent
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union_ids(self, left: int, right: int) -> None:
        left = self.find(left)
        right = self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1

    def union_values(self, values: Iterable[str]) -> int:
        ids = [self.add(value) for value in values]
        first = ids[0]
        for other in ids[1:]:
            self.union_ids(first, other)
        return first


def endpoint_nodes(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sequence = frame["sequence_sha256"].astype(str).to_numpy()
    endpoint = frame["standard_type"].astype(str).str.upper().to_numpy()
    molecule_a = frame["molecule_a_smiles"].astype(str).to_numpy()
    molecule_b = frame["molecule_b_smiles"].astype(str).to_numpy()
    left = np.asarray(
        [f"{s}|{e}|{m}" for s, e, m in zip(sequence, endpoint, molecule_a)],
        dtype=object,
    )
    right = np.asarray(
        [f"{s}|{e}|{m}" for s, e, m in zip(sequence, endpoint, molecule_b)],
        dtype=object,
    )
    return left, right


def pair_component_codes(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    union = UnionFind()
    left_ids = np.empty(len(left), dtype=np.int64)
    for index, (left_value, right_value) in enumerate(zip(left, right)):
        left_id = union.add(str(left_value))
        right_id = union.add(str(right_value))
        union.union_ids(left_id, right_id)
        left_ids[index] = left_id
    roots = np.asarray([union.find(int(value)) for value in left_ids], dtype=np.int64)
    return pd.factorize(roots, sort=False)[0].astype(np.int64)


def assay_component_codes(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    union = UnionFind()
    representatives = np.full(len(values), -1, dtype=np.int64)
    has_assay = np.zeros(len(values), dtype=bool)
    for index, observed in enumerate(values):
        assays = [] if observed is None else [str(value) for value in observed]
        if not assays:
            continue
        has_assay[index] = True
        representatives[index] = union.union_values([f"A:{value}" for value in assays])
    roots = np.full(len(values), -1, dtype=np.int64)
    roots[has_assay] = [union.find(int(value)) for value in representatives[has_assay]]
    positive = roots >= 0
    codes = np.full(len(values), -1, dtype=np.int64)
    codes[positive] = pd.factorize(roots[positive], sort=False)[0]
    return codes, has_assay


def multi_axis_component_codes(frame: pd.DataFrame) -> np.ndarray:
    union = UnionFind()
    representatives = np.empty(len(frame), dtype=np.int64)
    arrays = [
        frame["molecule_a_smiles"].astype(str).to_numpy(),
        frame["molecule_b_smiles"].astype(str).to_numpy(),
        frame["context_smiles"].astype(str).to_numpy(),
        frame["undirected_replacement"].astype(str).to_numpy(),
    ]
    for index, (molecule_a, molecule_b, context, replacement) in enumerate(zip(*arrays)):
        representatives[index] = union.union_values(
            (
                f"M:{molecule_a}",
                f"M:{molecule_b}",
                f"C:{context}",
                f"R:{replacement}",
            )
        )
    roots = np.asarray([union.find(int(value)) for value in representatives], dtype=np.int64)
    return pd.factorize(roots, sort=False)[0].astype(np.int64)


def select_group_closures(
    values: np.ndarray,
    *,
    anchor_mask: np.ndarray,
    selected_test: np.ndarray,
    construction_scene: np.ndarray,
    scene: str,
    target_new_rows: int,
    maximum_group_rows: int,
    maximum_total_test: int,
    seed: int,
    minimum_groups: int = 0,
) -> dict[str, Any]:
    valid = values >= 0 if np.issubdtype(values.dtype, np.number) else np.ones(len(values), dtype=bool)
    codes, uniques = pd.factorize(values[valid], sort=False)
    global_indices = np.flatnonzero(valid)
    order_local = np.argsort(codes, kind="stable")
    ordered_indices = global_indices[order_local]
    ordered_codes = codes[order_local]
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered_codes)) + 1, len(ordered_codes)]
    candidates: list[tuple[str, int, int]] = []
    excluded_anchor_groups = 0
    excluded_large_groups = 0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        indices = ordered_indices[start:end]
        if anchor_mask[indices].any():
            excluded_anchor_groups += 1
            continue
        if len(indices) > maximum_group_rows:
            excluded_large_groups += 1
            continue
        code = int(ordered_codes[start])
        key = stable_digest("m12-scene", seed, scene, str(uniques[code]))
        candidates.append((key, int(start), int(end)))
    candidates.sort()

    acquired = 0
    selected_groups = 0
    selected_group_sizes: list[int] = []
    for _, start, end in candidates:
        indices = ordered_indices[start:end]
        new_indices = indices[~selected_test[indices]]
        if not len(new_indices):
            continue
        if int(selected_test.sum()) + len(new_indices) > maximum_total_test:
            continue
        overshoot = acquired + len(new_indices) - target_new_rows
        if (
            overshoot > max(250, int(target_new_rows * 0.05))
            and acquired >= int(target_new_rows * 0.8)
            and selected_groups >= minimum_groups
        ):
            continue
        selected_test[indices] = True
        construction_scene[new_indices] = scene
        acquired += len(new_indices)
        selected_groups += 1
        selected_group_sizes.append(len(indices))
        if acquired >= target_new_rows and selected_groups >= minimum_groups:
            break
    return {
        "scene": scene,
        "target_new_rows": target_new_rows,
        "selected_new_rows": acquired,
        "selected_groups": selected_groups,
        "minimum_groups": minimum_groups,
        "maximum_selected_group_rows": max(selected_group_sizes, default=0),
        "excluded_anchor_groups": excluded_anchor_groups,
        "excluded_large_groups": excluded_large_groups,
        "candidate_groups": len(candidates),
    }


def allocate_counts(
    frame: pd.DataFrame,
    candidate_mask: np.ndarray,
    total: int,
    strata_columns: list[str],
) -> dict[tuple[str, ...], int]:
    if total <= 0:
        return {}
    strata = frame.loc[candidate_mask, strata_columns].astype(str)
    counts = strata.value_counts(sort=False)
    raw = counts / counts.sum() * total
    allocation = np.floor(raw).astype(int)
    remainder = total - int(allocation.sum())
    if remainder:
        fractions = (raw - allocation).sort_values(ascending=False, kind="stable")
        for key in fractions.index[:remainder]:
            allocation.loc[key] += 1
    result: dict[tuple[str, ...], int] = {}
    for key, value in allocation.items():
        normalized = key if isinstance(key, tuple) else (key,)
        result[tuple(map(str, normalized))] = int(value)
    return result


def select_hashed_rows(
    frame: pd.DataFrame,
    group_hashes: np.ndarray,
    candidate_mask: np.ndarray,
    selected_mask: np.ndarray,
    desired: int,
    *,
    seed: int,
    purpose: str,
    strata_columns: list[str],
    construction_scene: np.ndarray | None = None,
    scene: str | None = None,
) -> int:
    candidate_mask = candidate_mask & ~selected_mask
    desired = min(desired, int(candidate_mask.sum()))
    if desired <= 0:
        return 0
    allocation = allocate_counts(frame, candidate_mask, desired, strata_columns)
    chosen: list[int] = []
    stratum_arrays = [frame[column].astype(str).to_numpy() for column in strata_columns]
    strata_values = np.asarray(list(zip(*stratum_arrays)), dtype=object)
    for stratum, count in allocation.items():
        mask = candidate_mask.copy()
        for column_index, value in enumerate(stratum):
            mask &= strata_values[:, column_index] == value
        indices = np.flatnonzero(mask)
        scores = np.asarray(
            [stable_digest("m12-iid", seed, purpose, group_hashes[index].hex()) for index in indices],
            dtype=object,
        )
        selected = indices[np.argsort(scores, kind="stable")[:count]]
        chosen.extend(map(int, selected))
    if len(chosen) < desired:
        remaining = np.flatnonzero(candidate_mask & ~np.isin(np.arange(len(frame)), chosen))
        scores = np.asarray(
            [stable_digest("m12-iid-extra", seed, purpose, group_hashes[index].hex()) for index in remaining],
            dtype=object,
        )
        chosen.extend(map(int, remaining[np.argsort(scores, kind="stable")[: desired - len(chosen)]]))
    chosen_array = np.asarray(chosen[:desired], dtype=np.int64)
    selected_mask[chosen_array] = True
    if construction_scene is not None and scene is not None:
        construction_scene[chosen_array] = scene
    return len(chosen_array)


def flatten_lists(series: pd.Series) -> set[str]:
    return {
        str(value)
        for values in series
        for value in ([] if values is None else values)
    }


def distribution_counts(frame: pd.DataFrame, mask: np.ndarray) -> dict[str, Any]:
    subset = frame.loc[mask]
    molecules = set(subset["molecule_a_smiles"].astype(str)) | set(
        subset["molecule_b_smiles"].astype(str)
    )
    scaffolds = set(subset["scaffold_a"].astype(str)) | set(subset["scaffold_b"].astype(str))
    return {
        "rows": len(subset),
        "classification_valid_rows": int(
            ((~subset["four_class_conflict"].astype(bool)) & subset["delta_pactivity"].ne(0)).sum()
        ),
        "quality_tier": subset["quality_tier"].value_counts().sort_index().to_dict(),
        "endpoint": subset["standard_type"].str.upper().value_counts().sort_index().to_dict(),
        "four_class": subset["activity_four_class"].value_counts().reindex(CLASS_ORDER, fill_value=0).to_dict(),
        "delta": {
            "mean": float(subset["delta_pactivity"].mean()),
            "std": float(subset["delta_pactivity"].std(ddof=0)),
            "minimum": float(subset["delta_pactivity"].min()),
            "q01": float(subset["delta_pactivity"].quantile(0.01)),
            "q25": float(subset["delta_pactivity"].quantile(0.25)),
            "median": float(subset["delta_pactivity"].median()),
            "q75": float(subset["delta_pactivity"].quantile(0.75)),
            "q99": float(subset["delta_pactivity"].quantile(0.99)),
            "maximum": float(subset["delta_pactivity"].max()),
            "exact_zero": int(subset["delta_pactivity"].eq(0).sum()),
        },
        "unique": {
            "targets": int(subset["target_chembl_id"].nunique()),
            "sequences": int(subset["sequence_sha256"].nunique()),
            "sequence_clusters": int(subset["sequence_cluster"].nunique()),
            "molecules": len(molecules),
            "scaffolds": len(scaffolds),
            "contexts": int(subset["context_smiles"].nunique()),
            "replacements": int(subset["undirected_replacement"].nunique()),
            "assays": len(flatten_lists(subset["assay_ids"])),
            "lineages": len(flatten_lists(subset["lineage_a_sha256"]))
            + len(flatten_lists(subset["lineage_b_sha256"])),
        },
    }


def normalized_distribution(frame: pd.DataFrame, mask: np.ndarray, column: str) -> dict[str, float]:
    counts = frame.loc[mask, column].astype(str).value_counts(normalize=True)
    return {str(key): float(value) for key, value in counts.sort_index().items()}


def js_divergence(left: dict[str, float], right: dict[str, float]) -> float:
    keys = sorted(set(left) | set(right))
    p = np.asarray([left.get(key, 0.0) for key in keys], dtype=float)
    q = np.asarray([right.get(key, 0.0) for key in keys], dtype=float)
    return float(jensenshannon(p, q, base=2.0) ** 2)


def interpretation(rows: int, class_counts: dict[str, int]) -> str:
    if rows < 100 or min(class_counts.values(), default=0) == 0:
        return "不可稳定估计；只做逐例误差分析"
    if rows < 500:
        return "探索性；必须报告宽置信区间"
    if rows < 2_000:
        return "可发现大效应；不用于细粒度模型排名"
    if rows < 10_000:
        return "中等可信；必须做实体分组 bootstrap"
    return "可稳定比较；仍需实体分组 bootstrap"


def write_full_partitions(
    source_paths: list[Path],
    output: Path,
    evidence_to_partition: dict[str, str],
    evidence_to_primary: dict[str, str],
    evidence_to_scenes: dict[str, tuple[str, ...]],
) -> tuple[dict[str, Path], dict[str, Path]]:
    schema = pq.ParquetFile(source_paths[0]).schema_arrow
    main_paths = {
        "train_clean": output / "train_clean.parquet",
        "validation": output / "validation.parquet",
        "test": output / "test.parquet",
    }
    primary_dir = output / "test_primary"
    scenario_dir = output / "test_scenarios"
    primary_dir.mkdir(parents=True, exist_ok=True)
    scenario_dir.mkdir(parents=True, exist_ok=True)
    primary_paths = {name: primary_dir / f"{name}.parquet" for name in SCENE_ZH}
    scenario_paths = {name: scenario_dir / f"{name}.parquet" for name in SCENE_ZH if name != "other_mixed"}
    writers = {
        **{f"main:{name}": pq.ParquetWriter(path, schema, compression="zstd") for name, path in main_paths.items()},
        **{f"primary:{name}": pq.ParquetWriter(path, schema, compression="zstd") for name, path in primary_paths.items()},
        **{f"scenario:{name}": pq.ParquetWriter(path, schema, compression="zstd") for name, path in scenario_paths.items()},
    }
    try:
        for source in source_paths:
            parquet = pq.ParquetFile(source)
            for batch in parquet.iter_batches(batch_size=50_000):
                table = pa.Table.from_batches([batch])
                ids = list(map(str, table["evidence_id"].to_pylist()))
                selected: dict[str, list[int]] = {key: [] for key in writers}
                for index, evidence_id in enumerate(ids):
                    partition = evidence_to_partition[evidence_id]
                    selected[f"main:{partition}"].append(index)
                    if partition == "test":
                        primary = evidence_to_primary[evidence_id]
                        selected[f"primary:{primary}"].append(index)
                        for scene in evidence_to_scenes[evidence_id]:
                            selected[f"scenario:{scene}"].append(index)
                for key, indices in selected.items():
                    if indices:
                        writers[key].write_table(table.take(pa.array(indices, type=pa.int64())))
    finally:
        for writer in writers.values():
            writer.close()
    return main_paths, {**primary_paths, **{f"overlap_{key}": value for key, value in scenario_paths.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m11-root",
        type=Path,
        default=Path("data/processed/application/m11/full_clean_iid"),
        help="固定 M10 清洗全集；读取其 train/validation/test 并重新划分",
    )
    parser.add_argument(
        "--training-anchor",
        type=Path,
        default=Path("data/processed/application/m7/support_sets/S300k.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/application/m12/iid_dev_multiscenario_test"),
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--non-anchor-train-ratio", type=float, default=0.75)
    parser.add_argument("--non-anchor-validation-ratio", type=float, default=0.10)
    parser.add_argument("--non-anchor-test-ratio", type=float, default=0.15)
    parser.add_argument(
        "--inline-statistics",
        action="store_true",
        help="在同一进程继续做完整统计；默认释放构建进程后由独立 finalizer 统计，以降低峰值内存",
    )
    args = parser.parse_args()
    ratios = (
        args.non_anchor_train_ratio,
        args.non_anchor_validation_ratio,
        args.non_anchor_test_ratio,
    )
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-12) or any(value <= 0 for value in ratios):
        raise ValueError("非 anchor train/validation/test 比例必须为正且总和为1")

    m11_root = args.m11_root.resolve()
    anchor_path = args.training_anchor.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖：{output}")
    output.mkdir(parents=True, exist_ok=True)
    source_paths = [m11_root / name for name in ("train_clean.parquet", "validation.parquet", "test.parquet")]
    source_manifest_path = m11_root / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    tables = [pq.read_table(path, columns=list(META_COLUMNS)) for path in source_paths]
    frame = pa.concat_tables(tables).to_pandas()
    if frame["evidence_id"].duplicated().any():
        raise RuntimeError("固定清洗全集存在重复 evidence_id")

    group_hashes = canonical_visible_hash(frame)
    anchor_frame = pq.read_table(anchor_path, columns=list(VISIBLE_KEY_COLUMNS)).to_pandas()
    anchor_hashes = set(canonical_visible_hash(anchor_frame).tolist())
    anchor_mask = np.fromiter((value in anchor_hashes for value in group_hashes), dtype=bool)
    non_anchor_rows = int((~anchor_mask).sum())
    expected_test = round(non_anchor_rows * args.non_anchor_test_ratio)
    expected_validation = round(non_anchor_rows * args.non_anchor_validation_ratio)
    selected_test = np.zeros(len(frame), dtype=bool)
    construction_scene = np.full(len(frame), "", dtype=object)

    endpoint_left, endpoint_right = endpoint_nodes(frame)
    endpoint_components = pair_component_codes(endpoint_left, endpoint_right)
    scaffold_components = pair_component_codes(
        np.asarray([f"S:{value}" for value in frame["scaffold_a"].astype(str)], dtype=object),
        np.asarray([f"S:{value}" for value in frame["scaffold_b"].astype(str)], dtype=object),
    )
    assay_components, has_assay = assay_component_codes(frame["assay_ids"])
    multi_components = multi_axis_component_codes(frame)

    construction = []
    construction.append(
        select_group_closures(
            multi_components,
            anchor_mask=anchor_mask,
            selected_test=selected_test,
            construction_scene=construction_scene,
            scene="multi_axis_cold",
            target_new_rows=STRICT_SCENE_TARGETS["multi_axis_cold"],
            maximum_group_rows=2_000,
            maximum_total_test=expected_test,
            seed=args.seed,
        )
    )
    construction.append(
        select_group_closures(
            frame["sequence_cluster"].astype(str).to_numpy(),
            anchor_mask=anchor_mask,
            selected_test=selected_test,
            construction_scene=construction_scene,
            scene="sequence_cluster_cold",
            target_new_rows=STRICT_SCENE_TARGETS["sequence_cluster_cold"],
            maximum_group_rows=3_000,
            maximum_total_test=expected_test,
            seed=args.seed,
            minimum_groups=50,
        )
    )
    for scene, values, maximum in (
        ("endpoint_component_cold", endpoint_components, 5_000),
        ("molecule_scaffold_cold", scaffold_components, 3_000),
        ("context_cold", frame["context_smiles"].astype(str).to_numpy(), 1_000),
        ("replacement_cold", frame["undirected_replacement"].astype(str).to_numpy(), 1_000),
        ("assay_cold", assay_components, 2_000),
    ):
        construction.append(
            select_group_closures(
                np.asarray(values),
                anchor_mask=anchor_mask,
                selected_test=selected_test,
                construction_scene=construction_scene,
                scene=scene,
                target_new_rows=STRICT_SCENE_TARGETS[scene],
                maximum_group_rows=maximum,
                maximum_total_test=expected_test,
                seed=args.seed,
            )
        )

    strata_columns = ["quality_tier", "standard_type", "activity_four_class"]
    remaining_non_anchor = ~anchor_mask & ~selected_test
    # 能力测试最低覆盖：Tier1>=3500、Kd>=10000。它们属于测试富集，不用于总体患病率/先验估计。
    for purpose, column_mask, minimum in (
        ("tier1-coverage", frame["quality_tier"].eq("Tier1_internal").to_numpy(), 3_500),
        ("kd-coverage", frame["standard_type"].str.upper().eq("KD").to_numpy(), 10_000),
    ):
        current = int((selected_test & column_mask).sum())
        needed = max(0, minimum - current)
        select_hashed_rows(
            frame,
            group_hashes,
            remaining_non_anchor & column_mask,
            selected_test,
            needed,
            seed=args.seed,
            purpose=purpose,
            strata_columns=strata_columns,
            construction_scene=construction_scene,
            scene="iid_edge_candidate",
        )
        remaining_non_anchor = ~anchor_mask & ~selected_test
    fill = expected_test - int(selected_test.sum())
    select_hashed_rows(
        frame,
        group_hashes,
        remaining_non_anchor,
        selected_test,
        fill,
        seed=args.seed,
        purpose="iid-test-fill",
        strata_columns=strata_columns,
        construction_scene=construction_scene,
        scene="iid_edge_candidate",
    )
    if int(selected_test.sum()) != expected_test:
        raise RuntimeError(f"test 行数未达到合同：{selected_test.sum()} != {expected_test}")
    if (selected_test & anchor_mask).any():
        raise RuntimeError("anchor 行进入了 test")

    validation_mask = np.zeros(len(frame), dtype=bool)
    select_hashed_rows(
        frame,
        group_hashes,
        ~anchor_mask & ~selected_test,
        validation_mask,
        expected_validation,
        seed=args.seed,
        purpose="iid-validation",
        strata_columns=strata_columns,
    )
    train_mask = ~(selected_test | validation_mask)
    if not np.all(train_mask[anchor_mask]):
        raise RuntimeError("anchor 未全部进入 train")

    development_mask = train_mask | validation_mask
    train_endpoint_nodes = set(endpoint_left[train_mask]) | set(endpoint_right[train_mask])
    train_molecules = set(frame.loc[train_mask, "molecule_a_smiles"].astype(str)) | set(
        frame.loc[train_mask, "molecule_b_smiles"].astype(str)
    )
    train_contexts = set(frame.loc[train_mask, "context_smiles"].astype(str))
    train_replacements = set(frame.loc[train_mask, "undirected_replacement"].astype(str))
    train_clusters = set(frame.loc[train_mask, "sequence_cluster"].astype(str))

    def component_is_cold(codes: np.ndarray) -> np.ndarray:
        dev_codes = set(map(int, codes[development_mask & (codes >= 0)]))
        return np.asarray([value >= 0 and int(value) not in dev_codes for value in codes], dtype=bool)

    sequence_cluster_cold = ~frame["sequence_cluster"].astype(str).isin(
        set(frame.loc[development_mask, "sequence_cluster"].astype(str))
    ).to_numpy()
    endpoint_component_cold = component_is_cold(endpoint_components)
    molecule_scaffold_cold = component_is_cold(scaffold_components)
    assay_cold = component_is_cold(assay_components) & has_assay
    context_cold = ~frame["context_smiles"].astype(str).isin(
        set(frame.loc[development_mask, "context_smiles"].astype(str))
    ).to_numpy()
    replacement_cold = ~frame["undirected_replacement"].astype(str).isin(
        set(frame.loc[development_mask, "undirected_replacement"].astype(str))
    ).to_numpy()
    dev_molecules = set(frame.loc[development_mask, "molecule_a_smiles"].astype(str)) | set(
        frame.loc[development_mask, "molecule_b_smiles"].astype(str)
    )
    both_molecules_seen_dev = frame["molecule_a_smiles"].astype(str).isin(dev_molecules).to_numpy() & frame[
        "molecule_b_smiles"
    ].astype(str).isin(dev_molecules).to_numpy()
    multi_axis_cold = context_cold & ~both_molecules_seen_dev & replacement_cold
    iid_seen_node_edge = (
        frame["sequence_cluster"].astype(str).isin(train_clusters).to_numpy()
        & np.fromiter((value in train_endpoint_nodes for value in endpoint_left), dtype=bool)
        & np.fromiter((value in train_endpoint_nodes for value in endpoint_right), dtype=bool)
        & frame["molecule_a_smiles"].astype(str).isin(train_molecules).to_numpy()
        & frame["molecule_b_smiles"].astype(str).isin(train_molecules).to_numpy()
        & frame["context_smiles"].astype(str).isin(train_contexts).to_numpy()
        & frame["undirected_replacement"].astype(str).isin(train_replacements).to_numpy()
    )
    scene_flags = {
        "iid_seen_node_edge": iid_seen_node_edge & selected_test,
        "sequence_cluster_cold": sequence_cluster_cold & selected_test,
        "endpoint_component_cold": endpoint_component_cold & selected_test,
        "molecule_scaffold_cold": molecule_scaffold_cold & selected_test,
        "context_cold": context_cold & selected_test,
        "replacement_cold": replacement_cold & selected_test,
        "assay_cold": assay_cold & selected_test,
        "multi_axis_cold": multi_axis_cold & selected_test,
    }
    primary_scene = np.full(len(frame), "", dtype=object)
    unassigned = selected_test.copy()
    for scene in PRIMARY_PRIORITY:
        chosen = unassigned & scene_flags[scene]
        primary_scene[chosen] = scene
        unassigned[chosen] = False
    primary_scene[unassigned] = "other_mixed"

    partitions = np.full(len(frame), "train_clean", dtype=object)
    partitions[validation_mask] = "validation"
    partitions[selected_test] = "test"
    ids = frame["evidence_id"].astype(str).to_numpy()
    evidence_to_partition = dict(zip(ids, partitions))
    evidence_to_primary = {
        evidence_id: str(primary_scene[index])
        for index, evidence_id in enumerate(ids)
        if selected_test[index]
    }
    evidence_to_scenes = {
        evidence_id: tuple(scene for scene, mask in scene_flags.items() if mask[index])
        for index, evidence_id in enumerate(ids)
        if selected_test[index]
    }

    membership = pd.DataFrame(
        {
            "evidence_id": ids[selected_test],
            "construction_scene": construction_scene[selected_test],
            "primary_scene": primary_scene[selected_test],
            **{scene: mask[selected_test] for scene, mask in scene_flags.items()},
        }
    )
    membership_path = output / "test_scenario_membership.parquet"
    membership.to_parquet(membership_path, index=False)

    main_paths, scenario_paths = write_full_partitions(
        source_paths,
        output,
        evidence_to_partition,
        evidence_to_primary,
        evidence_to_scenes,
    )
    # 三个逐 evidence 映射只服务一次流式写盘，合计会占用大量 Python 堆内存。
    # 在统计阶段前立即释放，避免完整 114 万行元数据与映射同时驻留导致 OOM。
    del evidence_to_partition, evidence_to_primary, evidence_to_scenes
    del endpoint_left, endpoint_right, multi_components, anchor_frame, anchor_hashes
    gc.collect()
    construction_record = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "seed": args.seed,
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "training_anchor": str(anchor_path),
        "training_anchor_sha256": sha256_file(anchor_path),
        "non_anchor_rows": non_anchor_rows,
        "non_anchor_ratios": {
            "train_clean": args.non_anchor_train_ratio,
            "validation": args.non_anchor_validation_ratio,
            "test": args.non_anchor_test_ratio,
        },
        "rows": {
            "train_clean": int(train_mask.sum()),
            "validation": int(validation_mask.sum()),
            "test": int(selected_test.sum()),
        },
        "strict_scene_targets": STRICT_SCENE_TARGETS,
        "construction": construction,
        "membership": {
            "path": str(membership_path),
            "rows": len(membership),
            "sha256": sha256_file(membership_path),
        },
        "next_step": "run finalize_m12_iid_multiscenario_split.py in a fresh process",
    }
    atomic_write_json(output / "construction_record.json", construction_record)
    if not args.inline_statistics:
        print(json.dumps(construction_record, ensure_ascii=False, indent=2))
        return

    partition_masks = {
        "train_clean": train_mask,
        "train_non_anchor": train_mask & ~anchor_mask,
        "validation": validation_mask,
        "test": selected_test,
    }
    partition_stats = {name: distribution_counts(frame, mask) for name, mask in partition_masks.items()}
    scenario_stats: dict[str, Any] = {}
    for scene, mask in scene_flags.items():
        stats = distribution_counts(frame, mask)
        stats["interpretation"] = interpretation(stats["rows"], stats["four_class"])
        stats["recommended_minimum_rows"] = (
            50_000 if scene == "iid_seen_node_edge" else STRICT_SCENE_TARGETS.get(scene)
        )
        scenario_stats[scene] = stats
    primary_stats = {
        scene: distribution_counts(frame, selected_test & (primary_scene == scene))
        for scene in SCENE_ZH
    }

    scenes = list(scene_flags)
    overlap_matrix = {
        left: {right: int((scene_flags[left] & scene_flags[right]).sum()) for right in scenes}
        for left in scenes
    }
    overlap_frame = pd.DataFrame(overlap_matrix).reindex(index=scenes, columns=scenes)
    overlap_frame.to_csv(output / "test_scenario_overlap_matrix.csv", encoding="utf-8-sig")

    partition_rows = []
    for name, stats in partition_stats.items():
        partition_rows.append(
            {
                "partition": name,
                "rows": stats["rows"],
                "classification_valid_rows": stats["classification_valid_rows"],
                "delta_mean": stats["delta"]["mean"],
                "delta_std": stats["delta"]["std"],
                "tier1": stats["quality_tier"].get("Tier1_internal", 0),
                "tier2": stats["quality_tier"].get("Tier2_local_not_Tier1", 0),
                "ki": stats["endpoint"].get("KI", 0),
                "kd": stats["endpoint"].get("KD", 0),
                **{name_: stats["four_class"].get(name_, 0) for name_ in CLASS_ORDER},
            }
        )
    pd.DataFrame(partition_rows).to_csv(output / "partition_statistics.csv", index=False, encoding="utf-8-sig")
    scenario_rows = []
    for scene, stats in scenario_stats.items():
        scenario_rows.append(
            {
                "scene": scene,
                "scene_zh": SCENE_ZH[scene],
                "rows": stats["rows"],
                "classification_valid_rows": stats["classification_valid_rows"],
                "recommended_minimum_rows": stats["recommended_minimum_rows"],
                "interpretation": stats["interpretation"],
                "unique_targets": stats["unique"]["targets"],
                "unique_sequences": stats["unique"]["sequences"],
                "unique_sequence_clusters": stats["unique"]["sequence_clusters"],
                "unique_molecules": stats["unique"]["molecules"],
                "unique_contexts": stats["unique"]["contexts"],
                "unique_replacements": stats["unique"]["replacements"],
                "unique_assays": stats["unique"]["assays"],
                "tier1": stats["quality_tier"].get("Tier1_internal", 0),
                "kd": stats["endpoint"].get("KD", 0),
                **{name_: stats["four_class"].get(name_, 0) for name_ in CLASS_ORDER},
            }
        )
    pd.DataFrame(scenario_rows).to_csv(output / "test_scenario_statistics.csv", index=False, encoding="utf-8-sig")

    iid_columns = ["quality_tier", "standard_type", "activity_four_class"]
    iid_comparison: dict[str, Any] = {}
    for train_name, train_compare_mask in (
        ("full_train_vs_validation", train_mask),
        ("non_anchor_train_vs_validation", train_mask & ~anchor_mask),
    ):
        categorical = {}
        for column in iid_columns:
            left = normalized_distribution(frame, train_compare_mask, column)
            right = normalized_distribution(frame, validation_mask, column)
            categorical[column] = {
                "train": left,
                "validation": right,
                "jensen_shannon_divergence": js_divergence(left, right),
                "maximum_absolute_proportion_difference": max(
                    abs(left.get(key, 0.0) - right.get(key, 0.0))
                    for key in set(left) | set(right)
                ),
            }
        train_delta = frame.loc[train_compare_mask, "delta_pactivity"].to_numpy(float)
        validation_delta = frame.loc[validation_mask, "delta_pactivity"].to_numpy(float)
        pooled_std = math.sqrt((train_delta.var() + validation_delta.var()) / 2)
        iid_comparison[train_name] = {
            "categorical": categorical,
            "delta": {
                "train_mean": float(train_delta.mean()),
                "validation_mean": float(validation_delta.mean()),
                "train_std": float(train_delta.std()),
                "validation_std": float(validation_delta.std()),
                "standardized_mean_difference": float(
                    (validation_delta.mean() - train_delta.mean()) / pooled_std
                ),
                "ks_statistic": float(ks_2samp(train_delta, validation_delta).statistic),
            },
        }

    test_groups = set(group_hashes[selected_test].tolist())
    validation_groups = set(group_hashes[validation_mask].tolist())
    train_groups = set(group_hashes[train_mask].tolist())
    evidence_sets = {
        "train_clean": set(ids[train_mask]),
        "validation": set(ids[validation_mask]),
        "test": set(ids[selected_test]),
    }
    overlap_audit = {}
    for left, right in (("train_clean", "validation"), ("train_clean", "test"), ("validation", "test")):
        left_groups = {"train_clean": train_groups, "validation": validation_groups, "test": test_groups}[left]
        right_groups = {"train_clean": train_groups, "validation": validation_groups, "test": test_groups}[right]
        overlap_audit[f"{left}__{right}"] = {
            "evidence_id": len(evidence_sets[left] & evidence_sets[right]),
            "canonical_model_visible_group_including_reverse": len(left_groups & right_groups),
        }
    if any(value for pair in overlap_audit.values() for value in pair.values()):
        raise RuntimeError(f"分区硬泄露：{overlap_audit}")

    cold_audit = {
        "anchor_rows_in_test": int((anchor_mask & selected_test).sum()),
        "sequence_cluster_cold_overlap_with_development": len(
            set(frame.loc[scene_flags["sequence_cluster_cold"], "sequence_cluster"].astype(str))
            & set(frame.loc[development_mask, "sequence_cluster"].astype(str))
        ),
        "endpoint_component_cold_overlap_with_development": len(
            set(map(int, endpoint_components[scene_flags["endpoint_component_cold"]]))
            & set(map(int, endpoint_components[development_mask]))
        ),
        "scaffold_component_cold_overlap_with_development": len(
            set(map(int, scaffold_components[scene_flags["molecule_scaffold_cold"]]))
            & set(map(int, scaffold_components[development_mask]))
        ),
        "context_cold_overlap_with_development": len(
            set(frame.loc[scene_flags["context_cold"], "context_smiles"].astype(str))
            & set(frame.loc[development_mask, "context_smiles"].astype(str))
        ),
        "replacement_cold_overlap_with_development": len(
            set(frame.loc[scene_flags["replacement_cold"], "undirected_replacement"].astype(str))
            & set(frame.loc[development_mask, "undirected_replacement"].astype(str))
        ),
        "assay_component_cold_overlap_with_development": len(
            set(map(int, assay_components[scene_flags["assay_cold"]]))
            & set(map(int, assay_components[development_mask & has_assay]))
        ),
    }
    if any(cold_audit.values()):
        raise RuntimeError(f"冷启动隔离审计失败：{cold_audit}")

    artifacts = {}
    for name, path in main_paths.items():
        artifacts[name] = {
            "path": str(path),
            "rows": pq.ParquetFile(path).metadata.num_rows,
            "sha256": sha256_file(path),
        }
    scenario_artifacts = {}
    for name, path in scenario_paths.items():
        scenario_artifacts[name] = {
            "path": str(path),
            "rows": pq.ParquetFile(path).metadata.num_rows,
            "sha256": sha256_file(path),
        }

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
            "rows": len(frame),
            "source_artifacts": source_manifest["artifacts"],
            "cleaning_rules_inherited_unchanged": True,
        },
        "partition_contract": {
            "non_anchor_ratios": {
                "train_clean": args.non_anchor_train_ratio,
                "validation": args.non_anchor_validation_ratio,
                "test": args.non_anchor_test_ratio,
            },
            "non_anchor_rows": non_anchor_rows,
            "anchor_rows": int(anchor_mask.sum()),
            "anchor": {
                "path": str(anchor_path),
                "sha256": sha256_file(anchor_path),
                "rule": "anchor canonical visible groups, including A/B reverse equivalence, forced to train",
            },
            "train_validation": "test isolation first; remaining non-anchor groups use tier+endpoint+four-class stratified stable IID hash",
            "validation_use": "early stopping, checkpoint selection, calibration, and in-distribution fit monitoring only",
            "test_use": "frozen capability evaluation; scenario flags may overlap and primary_scene is mutually exclusive",
            "strict_cold_reference": "union(train, validation)",
            "iid_seen_reference": "train only",
            "test_capability_enrichment": {
                "Tier1_minimum": 3500,
                "Kd_minimum": 10000,
                "warning": "test is capability-enriched and is not a prevalence-weighted production estimate",
            },
        },
        "scene_definitions": {
            "iid_seen_node_edge": "两端 sequence-endpoint-molecule 节点、sequence cluster、分子、context、replacement 均在 train 已见，但完整边未见",
            "sequence_cluster_cold": "完整 sequence_cluster 不出现在 train 或 validation",
            "endpoint_component_cold": "sequence-endpoint-molecule 图连通分量整体不出现在 train 或 validation",
            "molecule_scaffold_cold": "scaffold-pair 图连通分量整体不出现在 train 或 validation",
            "context_cold": "context_smiles 不出现在 train 或 validation",
            "replacement_cold": "undirected_replacement 不出现在 train 或 validation",
            "assay_cold": "assay 共现连通分量整体不出现在 train 或 validation",
            "multi_axis_cold": "context 和 replacement 均冷，且至少一个分子不出现在 train 或 validation",
            "other_mixed": "不满足上述主场景的 test 行；保留用于完整测试，不单独作强能力声明",
        },
        "construction": construction,
        "partition_statistics": partition_stats,
        "scenario_statistics": scenario_stats,
        "primary_statistics": primary_stats,
        "iid_fit_comparison": iid_comparison,
        "overlap_audit": overlap_audit,
        "cold_isolation_audit": cold_audit,
        "scenario_overlap_matrix": overlap_matrix,
        "artifacts": artifacts,
        "scenario_artifacts": scenario_artifacts,
        "membership": {
            "path": str(membership_path),
            "rows": len(membership),
            "sha256": sha256_file(membership_path),
        },
        "blindness_limit": "母体与历史 M11 标签统计已在开发期查看；本数据是严格隔离的内部 benchmark，不宣称外部 pristine blind test",
        "warm_start_limit": "只有训练证据严格属于 anchor 的旧监督 checkpoint 才可初始化；当前 M11 checkpoint 禁止用于 M12",
    }
    manifest_path = output / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "rows": {name: stats["rows"] for name, stats in partition_stats.items()},
                "scenes": {name: stats["rows"] for name, stats in scenario_stats.items()},
                "cold_isolation_audit": cold_audit,
                "overlap_audit": overlap_audit,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
