#!/usr/bin/env python3
"""审计 M10 数据质量，构建保守清洗集、长尾采样权重和中文科研图。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import seaborn as sns
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
METAL_ATOMIC_NUMBERS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55, 56,
    57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92,
}
CLASS_ORDER = [
    "delta_lt_minus_1",
    "delta_minus_1_to_0",
    "delta_0_to_1",
    "delta_gt_1",
]
CLASS_LABEL_ZH = {
    "delta_lt_minus_1": "Δ < -1",
    "delta_minus_1_to_0": "-1 ≤ Δ < 0",
    "delta_0_to_1": "0 ≤ Δ ≤ 1",
    "delta_gt_1": "Δ > 1",
}
COLORS = {
    "blue": "#0F4D92",
    "blue2": "#5B7FCA",
    "teal": "#42949E",
    "red": "#B64342",
    "red_soft": "#E9A6A1",
    "green": "#2E9E44",
    "green_soft": "#AADCA9",
    "violet": "#9A4D8E",
    "gray": "#A8A8A8",
    "dark": "#484878",
    "gold": "#D29B2D",
}


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def quantiles(values: pd.Series) -> dict[str, float | None]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return {}
    return {
        str(q): float(clean.quantile(q))
        for q in (0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 1)
    }


def gini(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values) & (values >= 0)]
    if len(values) == 0 or values.sum() == 0:
        return 0.0
    ordered = np.sort(values)
    index = np.arange(1, len(ordered) + 1)
    return float((2 * np.sum(index * ordered) / np.sum(ordered) - len(ordered) - 1) / len(ordered))


def normalized_sequence(value: str) -> str:
    return "".join(str(value).upper().split())


def protein_table(frame: pd.DataFrame, esm_path: Path) -> pd.DataFrame:
    unique = frame.drop_duplicates("sequence_sha256").copy()
    esm = torch.load(esm_path, map_location="cpu", weights_only=False)
    features = esm["features"].float().numpy()
    index = {str(value): idx for idx, value in enumerate(esm["sequence_sha256_by_index"])}
    records = []
    for row in unique.itertuples(index=False):
        sequence = normalized_sequence(row.protein_sequence)
        bad = sorted(set(sequence) - CANONICAL_AA)
        embedding = features[index[str(row.sequence_sha256)]]
        mean_embedding = embedding[:480]
        max_embedding = embedding[480:960]
        records.append(
            {
                "sequence_sha256": str(row.sequence_sha256),
                "target_chembl_id": str(row.target_chembl_id),
                "target_name": str(row.target_name),
                "organism": str(row.target_organism),
                "sequence_length": len(sequence),
                "sha256_matches": hashlib.sha256(sequence.encode("ascii")).hexdigest()
                == str(row.sequence_sha256),
                "noncanonical_characters": "".join(bad),
                "noncanonical_count": sum(value not in CANONICAL_AA for value in sequence),
                "noncanonical_fraction": sum(value not in CANONICAL_AA for value in sequence)
                / max(1, len(sequence)),
                "esm_all_finite": bool(np.isfinite(embedding).all()),
                "esm_mean_l2": float(np.linalg.norm(mean_embedding)),
                "esm_max_l2": float(np.linalg.norm(max_embedding)),
                "hard_invalid_protein": bool(
                    len(sequence) < 50
                    or len(sequence) > 5000
                    or hashlib.sha256(sequence.encode("ascii")).hexdigest()
                    != str(row.sequence_sha256)
                    or not np.isfinite(embedding).all()
                    or sum(value not in CANONICAL_AA for value in sequence) / max(1, len(sequence))
                    > 0.05
                ),
            }
        )
    return pd.DataFrame(records)


def molecule_record(smiles: str) -> dict[str, Any]:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        return {
            "smiles": str(smiles),
            "rdkit_valid": False,
            "hard_invalid_molecule": True,
        }
    atoms = list(molecule.GetAtoms())
    heavy = molecule.GetNumHeavyAtoms()
    molecular_weight = Descriptors.MolWt(molecule)
    components = len(Chem.GetMolFrags(molecule))
    metal_count = sum(atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS for atom in atoms)
    dummy_count = sum(atom.GetAtomicNum() == 0 for atom in atoms)
    isotope_count = sum(atom.GetIsotope() != 0 for atom in atoms)
    radical_count = sum(atom.GetNumRadicalElectrons() > 0 for atom in atoms)
    hard_invalid = (
        components != 1
        or heavy < 5
        or heavy > 80
        or molecular_weight > 1000
        or metal_count > 0
        or dummy_count > 0
        or isotope_count > 0
    )
    return {
        "smiles": str(smiles),
        "rdkit_valid": True,
        "heavy_atoms": heavy,
        "molecular_weight": molecular_weight,
        "logp": Crippen.MolLogP(molecule),
        "tpsa": rdMolDescriptors.CalcTPSA(molecule),
        "rotatable_bonds": Lipinski.NumRotatableBonds(molecule),
        "rings": Lipinski.RingCount(molecule),
        "formal_charge": sum(atom.GetFormalCharge() for atom in atoms),
        "components": components,
        "metal_atoms": metal_count,
        "dummy_atoms": dummy_count,
        "isotope_atoms": isotope_count,
        "radical_atoms": radical_count,
        "representation_risk_radical": radical_count > 0,
        "hard_invalid_molecule": hard_invalid,
    }


def molecule_table(frame: pd.DataFrame) -> pd.DataFrame:
    smiles = pd.unique(
        pd.concat([frame["molecule_a_smiles"], frame["molecule_b_smiles"]], ignore_index=True)
    )
    return pd.DataFrame([molecule_record(str(value)) for value in smiles])


def add_frequency_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    molecule_counts = pd.concat(
        [result["molecule_a_id"], result["molecule_b_id"]], ignore_index=True
    ).value_counts()
    mappings = {
        "target_frequency": result["target_chembl_id"].value_counts(),
        "sequence_frequency": result["sequence_sha256"].value_counts(),
        "context_frequency": result["context_smiles"].value_counts(),
        "replacement_frequency": result["undirected_replacement"].value_counts(),
    }
    for name, counts in mappings.items():
        key = {
            "target_frequency": "target_chembl_id",
            "sequence_frequency": "sequence_sha256",
            "context_frequency": "context_smiles",
            "replacement_frequency": "undirected_replacement",
        }[name]
        result[name] = result[key].map(counts).astype(np.int64)
    result["molecule_a_frequency"] = result["molecule_a_id"].map(molecule_counts).astype(np.int64)
    result["molecule_b_frequency"] = result["molecule_b_id"].map(molecule_counts).astype(np.int64)
    result["minimum_molecule_frequency"] = result[
        ["molecule_a_frequency", "molecule_b_frequency"]
    ].min(axis=1)
    return result


def build_sampling_weights(clean: pd.DataFrame) -> pd.DataFrame:
    target_count = clean["target_chembl_id"].value_counts()
    class_count = clean["activity_four_class"].value_counts()
    endpoint_count = clean["standard_type"].str.upper().value_counts()
    tier_count = clean["quality_tier"].value_counts()
    count = len(clean)
    # 标签用温和的 inverse-sqrt 过采样；场景长尾采用有限目标占比和 target
    # 频率温度，最后与 65% 均匀采样混合，避免把单例证据无限放大。
    class_component = clean["activity_four_class"].map(
        {key: (count / value) ** 0.35 for key, value in class_count.items()}
    ).to_numpy(float)
    desired_endpoint = {"KI": 0.88, "KD": 0.12}
    endpoint_component = clean["standard_type"].str.upper().map(
        {
            key: desired_endpoint.get(key, value / count) / (value / count)
            for key, value in endpoint_count.items()
        }
    ).to_numpy(float)
    desired_tier1 = 0.03
    desired_tier = {
        "Tier1_internal": desired_tier1,
        "Tier2_local_not_Tier1": 1 - desired_tier1,
    }
    tier_component = clean["quality_tier"].map(
        {
            key: desired_tier.get(key, value / count) / (value / count)
            for key, value in tier_count.items()
        }
    ).to_numpy(float)
    target_component = clean["target_chembl_id"].map(
        {key: (np.median(target_count) / value) ** 0.25 for key, value in target_count.items()}
    ).to_numpy(float)
    raw = class_component * endpoint_component * tier_component * target_component
    raw = np.clip(raw, 0.20, 8.0)
    balanced_probability = raw / raw.sum()
    uniform_probability = np.full(count, 1.0 / count)
    probability = 0.65 * uniform_probability + 0.35 * balanced_probability
    weight = probability * count
    return pd.DataFrame(
        {
            "evidence_id": clean["evidence_id"].astype(str).to_numpy(),
            "sampling_weight": weight,
            "sampling_probability": probability,
            "raw_tail_weight": raw,
        }
    )


def setup_style(font_path: Path) -> None:
    fm.fontManager.addfont(str(font_path))
    family = fm.FontProperties(fname=str(font_path)).get_name()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    sns.set_context("paper", font_scale=0.92)


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=10)


def export_figure(fig: plt.Figure, output: Path) -> None:
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def rank_frequency(ax: plt.Axes, values: pd.Series, label: str, color: str) -> None:
    counts = np.sort(values.value_counts().to_numpy())[::-1]
    ax.plot(np.arange(1, len(counts) + 1), counts, lw=1.4, label=label, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")


def plot_label_evidence(frame: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.hist(frame["delta_pactivity"], bins=np.linspace(-4, 4, 121), color=COLORS["blue"], alpha=0.85)
    for value in (-1, 0, 1):
        ax.axvline(value, color=COLORS["red"] if value else COLORS["dark"], ls="--", lw=0.9)
    ax.set(xlabel="ΔpActivity", ylabel="样本数", title="连续标签主体与尾部")
    panel(ax, "a")

    ax = axes[0, 1]
    counts = frame["activity_four_class"].value_counts().reindex(CLASS_ORDER)
    bars = ax.bar([CLASS_LABEL_ZH[value] for value in counts.index], counts.values, color=[COLORS["red_soft"], COLORS["gray"], COLORS["blue2"], COLORS["red"]])
    ax.tick_params(axis="x", rotation=25)
    ax.set(ylabel="样本数", title="四分类长尾")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=6)
    panel(ax, "b")

    ax = axes[0, 2]
    assay = frame["assay_count"].clip(upper=5).value_counts().sort_index()
    ax.bar(assay.index.astype(str), assay.values, color=COLORS["teal"])
    ax.set_yscale("log")
    ax.set(xlabel="assay 数（≥5 合并）", ylabel="样本数（对数）", title="重复测量证据极薄")
    panel(ax, "c")

    ax = axes[1, 0]
    repeated = frame[frame["delta_std"].notna()]
    hb = ax.hexbin(
        repeated["delta_std"], repeated["delta_pactivity"].abs(), gridsize=45,
        mincnt=1, bins="log", cmap="Blues",
    )
    ax.axvline(1.0, color=COLORS["red"], ls="--", lw=1)
    ax.set(xlabel="跨 assay 标准差", ylabel="|ΔpActivity|", title="重复 assay 的异质性")
    fig.colorbar(hb, ax=ax, label="log10(计数)")
    panel(ax, "d")

    ax = axes[1, 1]
    flags = pd.Series(
        {
            "单 assay": (frame["assay_count"] == 1).mean(),
            "任一端 n=1": (frame[["min_n_a", "min_n_b"]].min(axis=1) == 1).mean(),
            "低置信度": (frame[["min_conf_a", "min_conf_b"]].min(axis=1) < 9).mean(),
            "符号冲突": frame["raw_sign_conflict"].mean(),
            "四类冲突": frame["four_class_conflict"].mean(),
            "|Δ|>3": (frame["delta_pactivity"].abs() > 3).mean(),
        }
    )
    ax.barh(flags.index[::-1], 100 * flags.values[::-1], color=COLORS["violet"])
    ax.set(xlabel="占比（%）", title="证据与标签风险")
    panel(ax, "e")

    ax = axes[1, 2]
    endpoint = pd.crosstab(frame["standard_type"], frame["activity_four_class"], normalize="index").reindex(columns=CLASS_ORDER)
    endpoint.plot(kind="bar", stacked=True, ax=ax, color=[COLORS["red_soft"], COLORS["gray"], COLORS["blue2"], COLORS["red"]], width=0.72)
    ax.set(xlabel="端点", ylabel="端点内占比", title="Ki/Kd 标签组成")
    ax.legend([CLASS_LABEL_ZH[value] for value in CLASS_ORDER], fontsize=6, loc="upper right")
    ax.tick_params(axis="x", rotation=0)
    panel(ax, "f")
    fig.suptitle("图 1｜标签分布、证据强度与异常值", fontsize=12, fontweight="bold")
    export_figure(fig, output)


def plot_protein(frame: pd.DataFrame, proteins: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.hist(proteins["sequence_length"], bins=60, color=COLORS["blue"], alpha=0.85)
    ax.axvline(50, color=COLORS["red"], ls="--", lw=1)
    ax.set(xlabel="序列长度", ylabel="唯一蛋白数", title="唯一蛋白长度分布")
    panel(ax, "a")

    ax = axes[0, 1]
    rank_frequency(ax, frame["target_chembl_id"], "靶点", COLORS["dark"])
    ax.set(xlabel="频数排名", ylabel="证据数", title="靶点证据呈强长尾")
    panel(ax, "b")

    ax = axes[0, 2]
    target_counts = frame["target_chembl_id"].value_counts()
    cumulative = np.cumsum(np.sort(target_counts.to_numpy())[::-1]) / len(frame)
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, color=COLORS["blue"], lw=1.6)
    ax.axhline(0.8, color=COLORS["gray"], ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set(xlabel="头部靶点数（对数）", ylabel="累计证据占比", title="少数靶点支配训练")
    panel(ax, "c")

    ax = axes[1, 0]
    organisms = frame["target_organism"].value_counts().head(10).sort_values()
    ax.barh(organisms.index, organisms.values, color=COLORS["teal"])
    ax.set_xscale("log")
    ax.set(xlabel="样本数（对数）", title="主要物种分布")
    panel(ax, "d")

    ax = axes[1, 1]
    ax.scatter(proteins["sequence_length"], proteins["esm_mean_l2"], s=8, alpha=0.45, color=COLORS["blue2"], rasterized=True)
    ax.set(xlabel="序列长度", ylabel="ESM mean token L2", title="蛋白表示范数审计")
    panel(ax, "e")

    ax = axes[1, 2]
    status = pd.Series(
        {
            "SHA 不匹配": (~proteins["sha256_matches"]).sum(),
            "ESM 非有限": (~proteins["esm_all_finite"]).sum(),
            "长度 <50": (proteins["sequence_length"] < 50).sum(),
            "非标准残基": (proteins["noncanonical_count"] > 0).sum(),
            "硬无效蛋白": proteins["hard_invalid_protein"].sum(),
        }
    )
    bars = ax.barh(status.index[::-1], status.values[::-1], color=[COLORS["red"], COLORS["red"], COLORS["red_soft"], COLORS["gold"], COLORS["dark"]][::-1])
    ax.set(xlabel="唯一蛋白数", title="蛋白质量门禁")
    for bar, value in zip(bars, status.values[::-1]):
        ax.text(value + 0.05, bar.get_y() + bar.get_height() / 2, str(int(value)), va="center", fontsize=7)
    panel(ax, "f")
    fig.suptitle("图 2｜蛋白信息质量与靶点长尾", fontsize=12, fontweight="bold")
    export_figure(fig, output)


def plot_molecule(frame: pd.DataFrame, molecules: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.hist(molecules["heavy_atoms"], bins=np.arange(4.5, 61.5, 1), color=COLORS["blue"], alpha=0.85)
    ax.set(xlabel="重原子数", ylabel="唯一分子数", title="分子大小已受上游边界约束")
    panel(ax, "a")

    ax = axes[0, 1]
    ax.hist(molecules["molecular_weight"], bins=60, color=COLORS["teal"], alpha=0.85)
    ax.set(xlabel="分子量", ylabel="唯一分子数", title="分子量分布")
    panel(ax, "b")

    ax = axes[0, 2]
    hb = ax.hexbin(molecules["molecular_weight"], molecules["logp"], gridsize=55, bins="log", mincnt=1, cmap="Blues")
    ax.set(xlabel="分子量", ylabel="cLogP", title="物化空间覆盖")
    fig.colorbar(hb, ax=ax, label="log10(计数)")
    panel(ax, "c")

    ax = axes[1, 0]
    molecule_ids = pd.concat([frame["molecule_a_id"], frame["molecule_b_id"]], ignore_index=True)
    rank_frequency(ax, molecule_ids, "分子", COLORS["dark"])
    ax.set(xlabel="频数排名", ylabel="出现次数", title="分子频次长尾")
    panel(ax, "d")

    ax = axes[1, 1]
    flags = pd.Series(
        {
            "RDKit 无效": (~molecules["rdkit_valid"]).sum(),
            "多组分/盐": (molecules["components"] != 1).sum(),
            "金属": (molecules["metal_atoms"] > 0).sum(),
            "dummy 原子": (molecules["dummy_atoms"] > 0).sum(),
            "同位素": (molecules["isotope_atoms"] > 0).sum(),
            "自由基（保留）": (molecules["radical_atoms"] > 0).sum(),
            "硬无效分子": molecules["hard_invalid_molecule"].sum(),
        }
    )
    ax.barh(flags.index[::-1], flags.values[::-1], color=[COLORS["red"], COLORS["red_soft"], COLORS["red"], COLORS["red"], COLORS["gold"], COLORS["gold"], COLORS["dark"]][::-1])
    ax.set(xlabel="唯一分子数", title="结构质量门禁")
    panel(ax, "e")

    ax = axes[1, 2]
    descriptors = ["formal_charge", "rotatable_bonds", "rings", "tpsa"]
    # 电荷等稀疏描述符的 IQR 可能为 0；此时回退到标准差，避免人为产生
    # 10^9 量级的“尾部”。图中只显示 [-6,6]，完整值仍保存在源数据。
    z = molecules[descriptors].apply(
        lambda col: (col - col.median())
        / max(float(col.quantile(0.75) - col.quantile(0.25)), float(col.std()), 1.0)
    ).clip(-6, 6)
    sns.boxplot(data=z, ax=ax, color="#B4C0E4", fliersize=0.7, linewidth=0.8)
    ax.set_xticks(np.arange(4), ["电荷", "可旋转键", "环数", "TPSA"], rotation=20)
    ax.set(ylabel="稳健标准化值", title="描述符尾部（仅审计，不输入模型）")
    panel(ax, "f")
    fig.suptitle("图 3｜分子结构质量、物化空间与频次长尾", fontsize=12, fontweight="bold")
    export_figure(fig, output)


def plot_tail_and_sampling(frame: pd.DataFrame, clean: pd.DataFrame, weights: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    ax = axes[0, 0]
    for column, label, color in (
        ("target_chembl_id", "靶点", COLORS["dark"]),
        ("context_smiles", "局部环境", COLORS["blue"]),
        ("undirected_replacement", "替换类别", COLORS["teal"]),
    ):
        rank_frequency(ax, frame[column], label, color)
    ax.legend(fontsize=7)
    ax.set(xlabel="频数排名", ylabel="样本数", title="关键场景频数长尾")
    panel(ax, "a")

    ax = axes[0, 1]
    singleton = pd.Series(
        {
            "靶点": (frame["target_frequency"] == 1).mean(),
            "局部环境": (frame["context_frequency"] == 1).mean(),
            "替换类别": (frame["replacement_frequency"] == 1).mean(),
            "至少一端单例分子": (frame["minimum_molecule_frequency"] == 1).mean(),
        }
    )
    ax.barh(singleton.index[::-1], singleton.values[::-1] * 100, color=COLORS["violet"])
    ax.set(xlabel="样本占比（%）", title="单例不是坏数据，而是冷启动覆盖")
    panel(ax, "b")

    ax = axes[0, 2]
    groups = {
        "靶点": frame["target_chembl_id"].value_counts().to_numpy(),
        "局部环境": frame["context_smiles"].value_counts().to_numpy(),
        "替换类别": frame["undirected_replacement"].value_counts().to_numpy(),
        "分子": pd.concat([frame["molecule_a_id"], frame["molecule_b_id"]]).value_counts().to_numpy(),
    }
    ax.bar(groups.keys(), [gini(value) for value in groups.values()], color=[COLORS["dark"], COLORS["blue"], COLORS["teal"], COLORS["violet"]])
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    ax.set(ylabel="Gini 系数", title="频数不均衡程度")
    panel(ax, "c")

    merged = clean[["evidence_id", "activity_four_class", "standard_type", "quality_tier", "target_chembl_id"]].merge(weights, on="evidence_id", validate="one_to_one")
    ax = axes[1, 0]
    original = merged["activity_four_class"].value_counts(normalize=True).reindex(CLASS_ORDER)
    expected = merged.groupby("activity_four_class")["sampling_probability"].sum().reindex(CLASS_ORDER)
    x = np.arange(4)
    ax.bar(x - 0.18, original.values, width=0.36, label="原始", color=COLORS["gray"])
    ax.bar(x + 0.18, expected.values, width=0.36, label="采样期望", color=COLORS["blue"])
    ax.set_xticks(x, [CLASS_LABEL_ZH[value] for value in CLASS_ORDER], rotation=25)
    ax.set(ylabel="占比", title="标签温和过采样")
    ax.legend(fontsize=7)
    panel(ax, "d")

    ax = axes[1, 1]
    categories = ["KD", "Tier1"]
    original_values = [
        (merged["standard_type"].str.upper() == "KD").mean(),
        (merged["quality_tier"] == "Tier1_internal").mean(),
    ]
    expected_values = [
        merged.loc[merged["standard_type"].str.upper() == "KD", "sampling_probability"].sum(),
        merged.loc[merged["quality_tier"] == "Tier1_internal", "sampling_probability"].sum(),
    ]
    x = np.arange(2)
    ax.bar(x - 0.18, original_values, width=0.36, label="原始", color=COLORS["gray"])
    ax.bar(x + 0.18, expected_values, width=0.36, label="采样期望", color=COLORS["teal"])
    ax.set_xticks(x, categories)
    ax.set(ylabel="占比", title="重要稀有场景过采样")
    ax.legend(fontsize=7)
    panel(ax, "e")

    ax = axes[1, 2]
    ax.hist(weights["sampling_weight"], bins=60, color=COLORS["blue2"], alpha=0.85)
    ax.axvline(1, color=COLORS["dark"], ls="--", lw=0.9)
    ax.set_yscale("log")
    ax.set(xlabel="每行相对采样权重", ylabel="样本数（对数）", title="65% 均匀 + 35% 长尾校正")
    panel(ax, "f")
    fig.suptitle("图 4｜场景长尾与受限过采样设计", fontsize=12, fontweight="bold")
    export_figure(fig, output)


def plot_cleaning_impact(frame: pd.DataFrame, clean: pd.DataFrame, audit: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    ax = axes[0, 0]
    stages = [
        ("原始 IID train", len(frame)),
        ("去硬无效结构", int((~audit["hard_invalid_input"]).sum())),
        ("去高异质回归标签", len(clean)),
    ]
    bars = ax.bar([value[0] for value in stages], [value[1] for value in stages], color=[COLORS["gray"], COLORS["blue2"], COLORS["green"]])
    ax.tick_params(axis="x", rotation=18)
    ax.set(ylabel="样本数", title="保守清洗流水线")
    for bar, (_, value) in zip(bars, stages):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=7)
    panel(ax, "a")

    ax = axes[0, 1]
    bins = np.linspace(-3.5, 3.5, 120)
    ax.hist(frame["delta_pactivity"], bins=bins, density=True, histtype="step", lw=1.5, color=COLORS["gray"], label="清洗前")
    ax.hist(clean["delta_pactivity"], bins=bins, density=True, histtype="step", lw=1.5, color=COLORS["green"], label="清洗后")
    ax.set(xlabel="ΔpActivity", ylabel="密度", title="不裁剪真实标签尾部")
    ax.legend(fontsize=7)
    panel(ax, "b")

    ax = axes[0, 2]
    reasons = pd.Series(
        {
            "蛋白硬无效": audit["hard_invalid_protein"].sum(),
            "分子硬无效": audit["hard_invalid_molecule"].sum(),
            "符号冲突": audit["raw_sign_conflict"].sum(),
            "跨 assay SD>1": audit["delta_std_gt_1"].sum(),
            "任一端 MAD>1": audit["max_mad_gt_1"].sum(),
            "清洗并集": (~audit["clean_keep"]).sum(),
        }
    )
    ax.barh(reasons.index[::-1], reasons.values[::-1], color=COLORS["red_soft"])
    ax.set(xlabel="受影响行数", title="排除原因可重叠")
    panel(ax, "c")

    ax = axes[1, 0]
    before = frame["activity_four_class"].value_counts(normalize=True).reindex(CLASS_ORDER)
    after = clean["activity_four_class"].value_counts(normalize=True).reindex(CLASS_ORDER)
    ratio = after / before
    ax.bar([CLASS_LABEL_ZH[value] for value in CLASS_ORDER], ratio.values, color=COLORS["blue"])
    ax.axhline(1, color=COLORS["dark"], ls="--", lw=0.8)
    ax.set_ylim(min(0.98, ratio.min() - 0.005), max(1.02, ratio.max() + 0.005))
    ax.tick_params(axis="x", rotation=25)
    ax.set(ylabel="清洗后/清洗前占比比值", title="类别结构基本保持")
    panel(ax, "d")

    ax = axes[1, 1]
    comparison = pd.DataFrame(
        {
            "Ki": [(frame["standard_type"] == "KI").mean(), (clean["standard_type"] == "KI").mean()],
            "Kd": [(frame["standard_type"] == "KD").mean(), (clean["standard_type"] == "KD").mean()],
            "Tier1": [(frame["quality_tier"] == "Tier1_internal").mean(), (clean["quality_tier"] == "Tier1_internal").mean()],
            "|Δ|>3": [(frame["delta_pactivity"].abs() > 3).mean(), (clean["delta_pactivity"].abs() > 3).mean()],
        }, index=["清洗前", "清洗后"]
    )
    comparison.T.plot(kind="bar", ax=ax, color=[COLORS["gray"], COLORS["green"]])
    ax.set(ylabel="占比", title="关键场景与标签尾部保持")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=7)
    panel(ax, "e")

    ax = axes[1, 2]
    numeric = pd.Series(
        {
            "总排除率": (~audit["clean_keep"]).mean(),
            "硬无效率": audit["hard_invalid_input"].mean(),
            "高异质标签率": audit["regression_instability"].mean(),
            "保留自由基场景": audit["representation_risk_radical"].mean(),
            "保留 |Δ|>3": (audit["delta_pactivity"].abs() > 3).mean(),
        }
    )
    ax.barh(numeric.index[::-1], numeric.values[::-1] * 100, color=[COLORS["green"], COLORS["red"], COLORS["red_soft"], COLORS["gold"], COLORS["blue"]][::-1])
    ax.set(xlabel="占原训练集比例（%）", title="清洗强度与保留项")
    panel(ax, "f")
    fig.suptitle("图 5｜清洗影响、分布保持与审计边界", fontsize=12, fontweight="bold")
    export_figure(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/application/m9/iid_development/iid_train.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("data/processed/application/m9/iid_development/iid_validation.parquet"))
    parser.add_argument("--calibration", type=Path, default=Path("data/processed/application/m9/iid_development/iid_calibration.parquet"))
    parser.add_argument("--esm-cache", type=Path, default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"))
    parser.add_argument("--font", type=Path, default=Path("assets/fonts/NotoSansCJKsc-Regular.otf"))
    parser.add_argument("--output-data", type=Path, default=Path("data/processed/application/m10/cleaning_v1"))
    parser.add_argument("--output-results", type=Path, default=Path("results/application/modeling/m10_data_cleaning"))
    args = parser.parse_args()

    train_path = args.train.resolve()
    validation_path = args.validation.resolve()
    calibration_path = args.calibration.resolve()
    output_data = args.output_data.resolve()
    output_results = args.output_results.resolve()
    figures = output_results / "figures"
    source_data = output_results / "figure_source_data"
    for path in (output_data, output_results, figures, source_data):
        path.mkdir(parents=True, exist_ok=True)

    train_table = pq.read_table(train_path)
    train = train_table.to_pandas()
    validation = pq.read_table(validation_path).to_pandas()
    calibration = pq.read_table(calibration_path).to_pandas()
    all_development = pd.concat([train, validation, calibration], ignore_index=True)
    train = add_frequency_columns(train)

    proteins = protein_table(all_development, args.esm_cache.resolve())
    molecules = molecule_table(all_development)
    proteins.to_parquet(output_results / "protein_quality.parquet", index=False)
    molecules.to_parquet(output_results / "molecule_quality.parquet", index=False)
    protein_invalid = proteins.set_index("sequence_sha256")["hard_invalid_protein"]
    molecule_invalid = molecules.set_index("smiles")["hard_invalid_molecule"]
    molecule_radical = molecules.set_index("smiles")["representation_risk_radical"]

    audit = train[
        [
            "evidence_id", "delta_pactivity", "target_chembl_id", "standard_type",
            "quality_tier", "activity_four_class", "sequence_sha256",
            "molecule_a_smiles", "molecule_b_smiles", "raw_sign_conflict",
            "four_class_conflict", "delta_std", "max_mad_a", "max_mad_b",
            "target_frequency", "context_frequency", "replacement_frequency",
            "minimum_molecule_frequency",
        ]
    ].copy()
    audit["hard_invalid_protein"] = audit["sequence_sha256"].map(protein_invalid).fillna(True)
    audit["hard_invalid_molecule"] = (
        audit["molecule_a_smiles"].map(molecule_invalid).fillna(True)
        | audit["molecule_b_smiles"].map(molecule_invalid).fillna(True)
    )
    audit["representation_risk_radical"] = (
        audit["molecule_a_smiles"].map(molecule_radical).fillna(False)
        | audit["molecule_b_smiles"].map(molecule_radical).fillna(False)
    )
    audit["delta_std_gt_1"] = audit["delta_std"].fillna(0) > 1.0
    audit["max_mad_gt_1"] = audit[["max_mad_a", "max_mad_b"]].max(axis=1) > 1.0
    audit["hard_invalid_input"] = audit["hard_invalid_protein"] | audit["hard_invalid_molecule"]
    audit["regression_instability"] = (
        audit["raw_sign_conflict"] | audit["delta_std_gt_1"] | audit["max_mad_gt_1"]
    )
    audit["clean_keep"] = ~audit["hard_invalid_input"] & ~audit["regression_instability"]
    audit.to_parquet(output_results / "row_cleaning_audit.parquet", index=False)

    keep = audit["clean_keep"].to_numpy(bool)
    clean_table = train_table.filter(pa.array(keep))
    clean_path = output_data / "iid_train_clean.parquet"
    pq.write_table(clean_table, clean_path, compression="zstd", row_group_size=50_000)
    clean = train.loc[keep].copy()
    weights = build_sampling_weights(clean)
    weights_path = output_data / "balanced_sampling_weights.parquet"
    weights.to_parquet(weights_path, index=False)

    merged = clean[["evidence_id", "activity_four_class", "standard_type", "quality_tier", "target_chembl_id"]].merge(weights, on="evidence_id", validate="one_to_one")
    probability = weights["sampling_probability"].to_numpy()
    sampling_summary = {
        "effective_sample_size": float(1.0 / np.square(probability).sum()),
        "effective_sample_size_fraction": float(1.0 / np.square(probability).sum() / len(clean)),
        "weight_quantiles": quantiles(weights["sampling_weight"]),
        "expected_class_share": merged.groupby("activity_four_class")["sampling_probability"].sum().to_dict(),
        "expected_endpoint_share": merged.assign(endpoint=merged["standard_type"].str.upper()).groupby("endpoint")["sampling_probability"].sum().to_dict(),
        "expected_tier_share": merged.groupby("quality_tier")["sampling_probability"].sum().to_dict(),
    }

    exclusions = {
        name: int(audit[name].sum())
        for name in (
            "hard_invalid_protein", "hard_invalid_molecule", "representation_risk_radical",
            "raw_sign_conflict", "delta_std_gt_1", "max_mad_gt_1",
            "hard_invalid_input", "regression_instability",
        )
    }
    exclusions["excluded_union"] = int((~audit["clean_keep"]).sum())
    distribution = {
        "rows": {"before": len(train), "after": len(clean), "excluded": len(train) - len(clean)},
        "exclusions": exclusions,
        "label_before": quantiles(train["delta_pactivity"]),
        "label_after": quantiles(clean["delta_pactivity"]),
        "class_before": train["activity_four_class"].value_counts().to_dict(),
        "class_after": clean["activity_four_class"].value_counts().to_dict(),
        "endpoint_before": train["standard_type"].value_counts().to_dict(),
        "endpoint_after": clean["standard_type"].value_counts().to_dict(),
        "tier_before": train["quality_tier"].value_counts().to_dict(),
        "tier_after": clean["quality_tier"].value_counts().to_dict(),
        "frequency": {
            column: {
                "unique": int(train[column].nunique()),
                "singleton_entity_rate": float((train[column].value_counts() == 1).mean()),
                "gini": gini(train[column].value_counts().to_numpy()),
                "count_quantiles": quantiles(train[column].value_counts()),
            }
            for column in ("target_chembl_id", "sequence_sha256", "context_smiles", "undirected_replacement")
        },
        "protein": {
            "unique": len(proteins),
            "hard_invalid": int(proteins["hard_invalid_protein"].sum()),
            "noncanonical": int((proteins["noncanonical_count"] > 0).sum()),
            "all_esm_finite": bool(proteins["esm_all_finite"].all()),
            "length_quantiles": quantiles(proteins["sequence_length"]),
        },
        "molecule": {
            "unique": len(molecules),
            "hard_invalid": int(molecules["hard_invalid_molecule"].sum()),
            "radical_retained": int(molecules["representation_risk_radical"].sum()),
            "heavy_atom_quantiles": quantiles(molecules["heavy_atoms"]),
            "molecular_weight_quantiles": quantiles(molecules["molecular_weight"]),
        },
        "sampling": sampling_summary,
    }

    manifest = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "protocol": "training-only cleaning derived without IID validation labels or capability-test predictions",
        "parent_train": {"path": str(train_path), "rows": train_table.num_rows, "sha256": sha256_file(train_path)},
        "validation_unchanged": {"path": str(validation_path), "rows": len(validation), "sha256": sha256_file(validation_path)},
        "calibration_unchanged": {"path": str(calibration_path), "rows": len(calibration), "sha256": sha256_file(calibration_path)},
        "clean_train": {"path": str(clean_path), "rows": clean_table.num_rows, "sha256": sha256_file(clean_path)},
        "sampling_weights": {"path": str(weights_path), "rows": len(weights), "sha256": sha256_file(weights_path)},
        "cleaning_rules": {
            "hard_invalid_protein": "sequence length <50 or >5000; SHA mismatch; >5% noncanonical residues; nonfinite ESM",
            "hard_invalid_molecule": "RDKit invalid; multi-component; heavy atoms outside [5,80]; MW>1000; metal/dummy/isotope",
            "regression_instability": "raw sign conflict OR delta_std>1 OR max endpoint MAD>1",
            "retained_by_design": ["reliable |delta| tails", "singletons/cold-start scenes", "rare Kd", "Tier1", "nitroxide radicals", "U/X/Z residues below 5%"],
        },
        "sampling_contract": {
            "method": "sampling with replacement; 65% uniform + 35% capped tail-balanced probability",
            "components": ["activity_four_class^-0.35", "target_frequency^-0.25", "KD desired 12%", "Tier1 desired 3%"],
            "raw_weight_clip": [0.2, 8.0],
            "validation_sampling": "never resampled; every row equal weight",
        },
        "distribution_summary": distribution,
    }
    manifest_path = output_data / "manifest.json"
    atomic_write_json(manifest_path, jsonable(manifest))
    atomic_write_json(output_results / "distribution_audit.json", jsonable(distribution))

    # 可复核的聚合图源数据。
    pd.DataFrame(
        {
            "delta_pactivity": train["delta_pactivity"],
            "clean_keep": keep,
            "activity_four_class": train["activity_four_class"],
            "standard_type": train["standard_type"],
            "quality_tier": train["quality_tier"],
        }
    ).to_parquet(source_data / "label_cleaning_source.parquet", index=False)
    proteins.to_csv(source_data / "protein_source.csv", index=False)
    molecules.to_csv(source_data / "molecule_source.csv", index=False)
    weights.to_csv(source_data / "sampling_weight_source.csv", index=False)

    setup_style(args.font.resolve())
    plot_label_evidence(train, figures / "figure_1_label_evidence")
    plot_protein(train, proteins, figures / "figure_2_protein_quality_tail")
    plot_molecule(train, molecules, figures / "figure_3_molecule_quality_tail")
    plot_tail_and_sampling(train, clean, weights, figures / "figure_4_tail_sampling")
    plot_cleaning_impact(train, clean, audit, figures / "figure_5_cleaning_impact")

    contract = {
        "core_conclusion_zh": "数据主体可学且分子结构已较干净；需排除极少数硬无效输入和高异质标签，并用受限混合采样缓解重要场景长尾，而不是删除冷启动或真实活性尾部。",
        "figure_archetype": "quantitative grid",
        "backend": "Python/matplotlib/seaborn only",
        "final_size": "10.8 × 6.4 inch per multi-panel figure",
        "exports": ["editable SVG", "PDF", "300-dpi PNG"],
        "integrity": "all exclusions recorded at row level; validation/calibration unchanged; plot source data exported",
        "reviewer_risk": "cleaning may change estimand; therefore original full IID validation remains the primary model-selection set",
    }
    atomic_write_json(output_results / "figure_contract.json", contract)
    result = {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "clean_train": manifest["clean_train"],
        "sampling_weights": manifest["sampling_weights"],
        "figures": sorted(str(path) for path in figures.glob("*.svg")),
        "distribution": distribution,
    }
    print(json.dumps(jsonable(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
