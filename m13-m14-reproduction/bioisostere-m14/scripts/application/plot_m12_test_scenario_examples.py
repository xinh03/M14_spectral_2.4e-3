#!/usr/bin/env python3
"""绘制 M12 八个测试场景的真实分子对示例与完整数据流程图。

Figure contract
---------------
Core conclusion: M12 在同一冻结清洗全集上同时保留 IID 拟合监控与八种可解释、
可审计的能力测试；每个场景的示例均来自对应冻结 Parquet，并按连接点标签精确
高亮被替换 fragment。
Archetype: schematic-led composite plus molecular image plates.
Backend: Python/matplotlib/RDKit only.
Final size: scenario page 180 x 158 mm; overview/workflow 180 x 220 mm.
Outputs: portable SVG, embedded-font PDF, 600-dpi PNG/TIFF and traceable CSV/JSON.
Reviewer risks: scene files overlap; examples illustrate semantics rather than model performance;
delta is oriented as pActivity(B)-pActivity(A); cold definitions use train union validation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import textwrap
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from bioisostere_pipeline.modeling.m8_topology_cache import derive_fragment_topology


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data/processed/application/m12/iid_dev_multiscenario_test"
DEFAULT_FIGURES = ROOT / "docs/figures/m12_scenario_examples"
DEFAULT_RESULTS = ROOT / "results/application/modeling/m12_split_visual_examples"
FONT_PATH = ROOT / "assets/fonts/NotoSansCJKsc-Regular.otf"

SOURCE_COLOR = (0.88, 0.39, 0.18)
DESTINATION_COLOR = (0.10, 0.52, 0.56)
LOSS_COLOR = "#A64B4B"
NEUTRAL_COLOR = "#6D7480"
GAIN_COLOR = "#287A68"
INK = "#26333B"
MUTED = "#64717B"
LIGHT_LINE = "#D7DEE2"
SEED = 20_260_803


SCENES: OrderedDict[str, dict[str, str]] = OrderedDict(
    [
        (
            "iid_seen_node_edge",
            {
                "title": "IID／已见节点新边",
                "short": "IID 新边",
                "definition": "关键节点均在训练集出现，但完整分子对输入边未出现",
                "question": "模型能否组合已见实体，预测未见的完整分子对？",
                "bootstrap": "target 与 assay 双口径",
            },
        ),
        (
            "sequence_cluster_cold",
            {
                "title": "蛋白序列簇冷启动",
                "short": "序列簇 cold",
                "definition": "完整 sequence cluster 不出现在 train 或 validation",
                "question": "模型能否迁移到未见的蛋白同源簇？",
                "bootstrap": "sequence cluster",
            },
        ),
        (
            "endpoint_component_cold",
            {
                "title": "端点连通分量冷启动",
                "short": "端点分量 cold",
                "definition": "sequence–Ki/Kd–molecule 图的整张连通分量未见",
                "question": "模型能否避开共享端点泄露，完成图级归纳？",
                "bootstrap": "endpoint component",
            },
        ),
        (
            "molecule_scaffold_cold",
            {
                "title": "分子／骨架冷启动",
                "short": "分子骨架 cold",
                "definition": "A/B 骨架图的完整连通分量不出现在 development",
                "question": "模型能否泛化到真正未见的化学骨架系列？",
                "bootstrap": "scaffold component",
            },
        ),
        (
            "context_cold",
            {
                "title": "局部环境冷启动",
                "short": "局部环境 cold",
                "definition": "完整 context_smiles 不出现在 train 或 validation",
                "question": "模型能否把替换规律迁移到未见局部化学环境？",
                "bootstrap": "context 与 target",
            },
        ),
        (
            "replacement_cold",
            {
                "title": "替换规则冷启动",
                "short": "替换规则 cold",
                "definition": "完整无向 fragment-pair 替换不出现在 development",
                "question": "模型能否推断从未见过的替换，而不是查表记忆？",
                "bootstrap": "replacement 与 target",
            },
        ),
        (
            "assay_cold",
            {
                "title": "Assay 连通分量冷启动",
                "short": "Assay cold",
                "definition": "assay 共现图的整张连通分量不出现在 development",
                "question": "模型能否跨实验来源或实验系列迁移？",
                "bootstrap": "assay component",
            },
        ),
        (
            "multi_axis_cold",
            {
                "title": "多轴冷启动",
                "short": "多轴 cold",
                "definition": "context 与 replacement 均未见，且至少一个分子未见",
                "question": "模型在接近真实未知化学空间时还能否泛化？",
                "bootstrap": "multi-axis component 与 target",
            },
        ),
    ]
)


CASE_TYPES: OrderedDict[str, dict[str, Any]] = OrderedDict(
    [
        (
            "loss",
            {
                "label": "显著降低",
                "condition": lambda values: values < -1.0,
                "target": -1.4,
                "color": LOSS_COLOR,
            },
        ),
        (
            "neutral",
            {
                "label": "近似不变",
                "condition": lambda values: (values >= -0.25) & (values <= 0.25),
                "target": 0.0,
                "color": NEUTRAL_COLOR,
            },
        ),
        (
            "gain",
            {
                "label": "显著提升",
                "condition": lambda values: values > 1.0,
                "target": 1.4,
                "color": GAIN_COLOR,
            },
        ),
    ]
)


FLOW_DEFINITIONS = {
    "iid_seen_node_edge": "关键节点均见，完整分子对输入边未见",
    "sequence_cluster_cold": "完整 sequence cluster 未见",
    "endpoint_component_cold": "sequence–Ki/Kd–molecule 整体分量未见",
    "molecule_scaffold_cold": "A/B 骨架图完整分量未见",
    "context_cold": "完整 context_smiles 未见",
    "replacement_cold": "完整无向 fragment-pair 未见",
    "assay_cold": "assay 共现图完整分量未见",
    "multi_axis_cold": "context、replacement 均未见，且至少一分子未见",
}


READ_COLUMNS = [
    "evidence_id",
    "target_chembl_id",
    "target_name",
    "standard_type",
    "sequence_cluster",
    "molecule_a_smiles",
    "molecule_b_smiles",
    "fragment_a",
    "fragment_b",
    "context_smiles",
    "delta_pactivity",
    "quality_tier",
    "activity_class",
    "activity_four_class",
    "cut_count",
    "assay_chembl_ids",
    "undirected_replacement",
]


@dataclass
class SelectedCase:
    scene: str
    case_type: str
    row: dict[str, Any]
    molecule_a: Chem.Mol
    molecule_b: Chem.Mol
    highlight_a: list[int]
    highlight_b: list[int]
    scenario_memberships: list[str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_matplotlib() -> str:
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"缺少中文字体：{FONT_PATH}")
    font_manager.fontManager.addfont(str(FONT_PATH))
    family = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": [family, "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    return family


def save_figure(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output.with_suffix(".svg")
    fig.savefig(svg_path)
    # 保留 SVG 可编辑文本，并以仓库内字体的相对路径确保中文在浏览器中可重现。
    relative_font = os.path.relpath(FONT_PATH, svg_path.parent).replace(os.sep, "/")
    svg = svg_path.read_text(encoding="utf-8")
    font_face = (
        "<style type=\"text/css\">"
        "@font-face{font-family:'Noto Sans CJK SC';"
        f"src:url('{relative_font}') format('opentype');font-weight:normal;font-style:normal;}}"
        "</style>"
    )
    svg = svg.replace("<defs>", f"<defs>{font_face}", 1)
    svg_path.write_text(svg, encoding="utf-8")
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=600)
    fig.savefig(
        output.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def _fragment_mapping(
    parent_smiles: str,
    context_smiles: str,
    fragment_smiles: str,
) -> tuple[Chem.Mol, list[int]]:
    molecule = Chem.MolFromSmiles(parent_smiles)
    if molecule is None:
        raise ValueError("母体分子无法解析")
    topology = derive_fragment_topology(parent_smiles, context_smiles, fragment_smiles)
    if topology.atom_count != molecule.GetNumAtoms():
        raise ValueError("片段 mask 与母体原子数不一致")
    highlighted = topology.fragment_mask.nonzero(as_tuple=False).flatten().tolist()
    if not highlighted:
        raise ValueError("片段没有映射到母体重原子")
    return molecule, [int(value) for value in highlighted]


def _valid_case(row: pd.Series) -> tuple[Chem.Mol, Chem.Mol, list[int], list[int]] | None:
    try:
        molecule_a, highlight_a = _fragment_mapping(
            str(row["molecule_a_smiles"]),
            str(row["context_smiles"]),
            str(row["fragment_a"]),
        )
        molecule_b, highlight_b = _fragment_mapping(
            str(row["molecule_b_smiles"]),
            str(row["context_smiles"]),
            str(row["fragment_b"]),
        )
    except (ValueError, RuntimeError):
        return None
    heavy_a = molecule_a.GetNumHeavyAtoms()
    heavy_b = molecule_b.GetNumHeavyAtoms()
    if min(heavy_a, heavy_b) < 8 or max(heavy_a, heavy_b) > 45:
        return None
    if max(len(highlight_a), len(highlight_b)) > 16:
        return None
    return molecule_a, molecule_b, highlight_a, highlight_b


def _membership_lookup(path: Path) -> dict[str, list[str]]:
    frame = pd.read_parquet(path)
    lookup: dict[str, list[str]] = {}
    for row in frame.itertuples(index=False):
        lookup[str(row.evidence_id)] = [
            scene for scene in SCENES if bool(getattr(row, scene))
        ]
    return lookup


def select_cases(
    data_root: Path,
    membership: dict[str, list[str]],
) -> tuple[dict[str, list[SelectedCase]], dict[str, dict[str, int]]]:
    selected: dict[str, list[SelectedCase]] = {}
    diagnostics: dict[str, dict[str, int]] = {}
    used_evidence: set[str] = set()
    used_targets_global: set[str] = set()

    for scene in SCENES:
        path = data_root / "test_scenarios" / f"{scene}.parquet"
        frame = pd.read_parquet(path, columns=READ_COLUMNS)
        delta = frame["delta_pactivity"].astype(float)
        scene_cases: list[SelectedCase] = []
        used_targets_scene: set[str] = set()
        used_replacements_scene: set[str] = set()
        diagnostics[scene] = {"rows": int(len(frame)), "validated_candidates": 0}

        for case_type, config in CASE_TYPES.items():
            subset = frame.loc[config["condition"](delta)].copy()
            diagnostics[scene][f"eligible_{case_type}"] = int(len(subset))
            subset["_tier_rank"] = (~subset["quality_tier"].eq("Tier1_internal")).astype(int)
            subset["_delta_distance"] = (
                subset["delta_pactivity"].astype(float) - float(config["target"])
            ).abs()
            subset["_global_target_penalty"] = subset["target_chembl_id"].astype(str).isin(
                used_targets_global
            ).astype(int)
            subset = subset.sort_values(
                ["_tier_rank", "_global_target_penalty", "_delta_distance", "evidence_id"],
                kind="mergesort",
            )

            chosen: SelectedCase | None = None
            # 先严格要求场景内 target/replacement 唯一且跨场景 evidence 唯一；必要时逐级放宽。
            for require_unique_target, require_unique_replacement, require_new_evidence in (
                (True, True, True),
                (True, False, True),
                (False, False, True),
                (False, False, False),
            ):
                for _, row in subset.head(3000).iterrows():
                    evidence_id = str(row["evidence_id"])
                    target = str(row["target_chembl_id"])
                    replacement = str(row["undirected_replacement"])
                    if require_new_evidence and evidence_id in used_evidence:
                        continue
                    if require_unique_target and target in used_targets_scene:
                        continue
                    if require_unique_replacement and replacement in used_replacements_scene:
                        continue
                    validated = _valid_case(row)
                    diagnostics[scene]["validated_candidates"] += 1
                    if validated is None:
                        continue
                    molecule_a, molecule_b, highlight_a, highlight_b = validated
                    cleaned = {
                        key: (value.item() if isinstance(value, np.generic) else value)
                        for key, value in row.to_dict().items()
                        if not key.startswith("_")
                    }
                    chosen = SelectedCase(
                        scene=scene,
                        case_type=case_type,
                        row=cleaned,
                        molecule_a=molecule_a,
                        molecule_b=molecule_b,
                        highlight_a=highlight_a,
                        highlight_b=highlight_b,
                        scenario_memberships=membership.get(evidence_id, [scene]),
                    )
                    break
                if chosen is not None:
                    break
            if chosen is None:
                raise RuntimeError(f"{scene}/{case_type} 无法找到可精确高亮的案例")
            scene_cases.append(chosen)
            evidence_id = str(chosen.row["evidence_id"])
            target = str(chosen.row["target_chembl_id"])
            replacement = str(chosen.row["undirected_replacement"])
            used_evidence.add(evidence_id)
            used_targets_scene.add(target)
            used_targets_global.add(target)
            used_replacements_scene.add(replacement)
        selected[scene] = scene_cases
    return selected, diagnostics


def render_molecule(
    molecule: Chem.Mol,
    highlighted: list[int],
    color: tuple[float, float, float],
    *,
    width: int = 1200,
    height: int = 650,
) -> Image.Image:
    molecule = Chem.Mol(molecule)
    rdDepictor.Compute2DCoords(molecule)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    options = drawer.drawOptions()
    options.clearBackground = True
    options.backgroundColour = (1.0, 1.0, 1.0, 1.0)
    options.fillHighlights = True
    options.highlightRadius = 0.23
    options.bondLineWidth = 2.1
    options.minFontSize = 15
    options.maxFontSize = 29
    highlight_set = set(highlighted)
    highlighted_bonds = [
        bond.GetIdx()
        for bond in molecule.GetBonds()
        if bond.GetBeginAtomIdx() in highlight_set and bond.GetEndAtomIdx() in highlight_set
    ]
    atom_colors = {index: color for index in highlighted}
    bond_colors = {index: color for index in highlighted_bonds}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        molecule,
        highlightAtoms=highlighted,
        highlightBonds=highlighted_bonds,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def _short(value: Any, width: int) -> str:
    text = str(value) if value is not None else ""
    return textwrap.shorten(text, width=width, placeholder="…")


def _format_assays(value: Any) -> str:
    if isinstance(value, np.ndarray):
        values = value.tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [str(value)]
    cleaned = [str(item) for item in values if str(item) not in {"", "nan", "None"}]
    if not cleaned:
        return "未记录"
    return ", ".join(cleaned[:2]) + ("…" if len(cleaned) > 2 else "")


def _case_row(ax: plt.Axes, case: SelectedCase, index: int) -> None:
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            linewidth=0.75,
            edgecolor=LIGHT_LINE,
            facecolor="#FCFDFD",
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    config = CASE_TYPES[case.case_type]
    row = case.row
    delta = float(row["delta_pactivity"])
    target = f"{row['target_chembl_id']} · {_short(row.get('target_name'), 44)}"
    tier = "Tier1" if row["quality_tier"] == "Tier1_internal" else "Tier2"
    ax.text(
        0.014,
        0.955,
        f"案例 {index}｜{config['label']}｜{target}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.4,
        color=INK,
        fontweight="bold",
    )
    ax.text(
        0.986,
        0.955,
        f"{str(row['standard_type']).title()} · {tier} · assay {_format_assays(row.get('assay_chembl_ids'))}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.1,
        color=MUTED,
    )

    left = ax.inset_axes([0.010, 0.165, 0.415, 0.69])
    right = ax.inset_axes([0.575, 0.165, 0.415, 0.69])
    left.imshow(render_molecule(case.molecule_a, case.highlight_a, SOURCE_COLOR))
    right.imshow(render_molecule(case.molecule_b, case.highlight_b, DESTINATION_COLOR))
    left.set_axis_off()
    right.set_axis_off()
    left.set_title(f"原分子 A｜高亮 {len(case.highlight_a)} 个原子", fontsize=6.2, color="#99451F", pad=1)
    right.set_title(f"改造分子 B｜高亮 {len(case.highlight_b)} 个原子", fontsize=6.2, color="#176D72", pad=1)

    ax.annotate(
        "",
        xy=(0.56, 0.51),
        xytext=(0.44, 0.51),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": config["color"]},
    )
    ax.text(
        0.50,
        0.61,
        f"ΔpActivity\n{delta:+.3f}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.0,
        color=config["color"],
        fontweight="bold",
    )
    ax.text(
        0.50,
        0.38,
        "B − A",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.5,
        color=MUTED,
    )
    fragments = f"fragment：{_short(row['fragment_a'], 43)}  →  {_short(row['fragment_b'], 43)}"
    memberships = "；".join(SCENES[name]["short"] for name in case.scenario_memberships)
    ax.text(0.018, 0.075, fragments, transform=ax.transAxes, fontsize=5.8, color=INK, va="bottom")
    ax.text(
        0.982,
        0.075,
        f"同时归属：{memberships}",
        transform=ax.transAxes,
        fontsize=5.5,
        color=MUTED,
        va="bottom",
        ha="right",
    )


def plot_scene_page(
    scene: str,
    cases: list[SelectedCase],
    scene_rows: int,
    output: Path,
) -> None:
    info = SCENES[scene]
    fig = plt.figure(figsize=(7.0866, 6.2205))  # 180 x 158 mm
    fig.text(0.035, 0.965, info["title"], fontsize=10.5, fontweight="bold", color=INK, va="top")
    fig.text(
        0.035,
        0.925,
        f"N = {scene_rows:,}｜判定：{info['definition']}｜测试：{info['question']}",
        fontsize=6.6,
        color=MUTED,
        va="top",
    )
    fig.text(
        0.965,
        0.965,
        "橙色：A 端被替换片段   青色：B 端新片段",
        fontsize=6.0,
        color=MUTED,
        ha="right",
        va="top",
    )
    positions = [(0.035, 0.635, 0.93, 0.25), (0.035, 0.355, 0.93, 0.25), (0.035, 0.075, 0.93, 0.25)]
    for index, (case, position) in enumerate(zip(cases, positions), 1):
        _case_row(fig.add_axes(position), case, index)
    fig.text(
        0.035,
        0.025,
        f"说明：ΔpActivity = pActivity(B) − pActivity(A)；示例仅解释场景语义，不代表模型性能。建议 bootstrap：{info['bootstrap']}。",
        fontsize=5.8,
        color=MUTED,
        va="bottom",
    )
    save_figure(fig, output)
    plt.close(fig)


def plot_overview(
    selected: dict[str, list[SelectedCase]],
    manifest: dict[str, Any],
    output: Path,
) -> None:
    fig = plt.figure(figsize=(7.0866, 8.6614))  # 180 x 220 mm
    fig.text(0.035, 0.975, "M12 八个测试场景：真实分子对速览", fontsize=10.5, fontweight="bold", color=INK, va="top")
    fig.text(
        0.035,
        0.948,
        "每个场景展示1个代表性案例；详细页另含活性降低、近似不变和活性提升各1例。高亮由连接点标签精确映射。",
        fontsize=6.5,
        color=MUTED,
        va="top",
    )
    grid = fig.add_gridspec(4, 2, left=0.04, right=0.96, bottom=0.045, top=0.92, hspace=0.17, wspace=0.10)
    for index, scene in enumerate(SCENES):
        # 轮换三种结果，避免速览只呈现单一标签。
        case = selected[scene][index % 3]
        row = case.row
        info = SCENES[scene]
        config = CASE_TYPES[case.case_type]
        ax = fig.add_subplot(grid[index // 2, index % 2])
        ax.set_axis_off()
        ax.add_patch(
            FancyBboxPatch(
                (0, 0), 1, 1, boxstyle="round,pad=0.008,rounding_size=0.015",
                linewidth=0.7, edgecolor=LIGHT_LINE, facecolor="#FCFDFD",
                transform=ax.transAxes, clip_on=False,
            )
        )
        n = int(manifest["scenario_statistics"][scene]["rows"])
        ax.text(0.025, 0.95, f"{index + 1}. {info['title']}", fontsize=7.3, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
        ax.text(0.975, 0.95, f"N={n:,}", fontsize=5.8, color=MUTED, ha="right", va="top", transform=ax.transAxes)
        left = ax.inset_axes([0.02, 0.25, 0.39, 0.56])
        right = ax.inset_axes([0.59, 0.25, 0.39, 0.56])
        left.imshow(render_molecule(case.molecule_a, case.highlight_a, SOURCE_COLOR, width=800, height=480))
        right.imshow(render_molecule(case.molecule_b, case.highlight_b, DESTINATION_COLOR, width=800, height=480))
        left.set_axis_off(); right.set_axis_off()
        ax.annotate("", xy=(0.57, 0.52), xytext=(0.43, 0.52), xycoords="axes fraction", arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": config["color"]})
        ax.text(0.50, 0.64, f"{float(row['delta_pactivity']):+.2f}", fontsize=6.3, color=config["color"], ha="center", fontweight="bold", transform=ax.transAxes)
        ax.text(0.025, 0.17, f"{config['label']}｜{row['target_chembl_id']}｜{str(row['standard_type']).title()}", fontsize=5.8, color=INK, transform=ax.transAxes)
        ax.text(0.025, 0.07, _short(info["definition"], 43), fontsize=5.2, color=MUTED, transform=ax.transAxes)
    fig.text(0.04, 0.018, "注：场景允许重叠，八个 N 不能相加；ΔpActivity = pActivity(B) − pActivity(A)。", fontsize=5.8, color=MUTED)
    save_figure(fig, output)
    plt.close(fig)


def _box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    body: str,
    *,
    face: str,
    edge: str,
    title_size: float = 6.8,
    body_size: float = 5.5,
    zorder: int = 3,
) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=0.8, edgecolor=edge, facecolor=face,
        transform=ax.transAxes, zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(x + 0.014, y + height - 0.018, title, transform=ax.transAxes, va="top", fontsize=title_size, color=INK, fontweight="bold", zorder=zorder + 1)
    ax.text(x + 0.014, y + height - 0.054, body, transform=ax.transAxes, va="top", fontsize=body_size, color=MUTED, linespacing=1.32, zorder=zorder + 1)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, color: str = "#82919A", width: float = 0.9, zorder: int = 2) -> None:
    ax.add_patch(FancyArrowPatch(start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=8, linewidth=width, color=color, zorder=zorder, connectionstyle="arc3,rad=0"))


def _stage_band(ax: plt.Axes, y: float, height: float, number: str, title: str) -> None:
    ax.add_patch(Rectangle((0.012, y), 0.976, height, transform=ax.transAxes, facecolor="#F7F9FA", edgecolor="none", zorder=0))
    ax.text(0.018, y + height - 0.014, number, transform=ax.transAxes, va="top", fontsize=13, color="#B8C3C9", fontweight="bold")
    ax.text(0.055, y + height - 0.014, title, transform=ax.transAxes, va="top", fontsize=7.5, color=INK, fontweight="bold")


def plot_workflow(manifest: dict[str, Any], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0866, 8.6614))  # 180 x 220 mm
    ax.set_axis_off()
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.94)
    fig.suptitle("M12 数据构建、泄露审计、训练与多场景评价流程", x=0.03, y=0.985, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    fig.text(0.03, 0.955, "原则：先冻结测试能力边界，再构建 IID development；validation 只选权重，test 只在模型冻结后使用。", fontsize=6.3, color=MUTED)

    _stage_band(ax, 0.835, 0.145, "1", "证据规范化与固定清洗")
    _box(ax, (0.08, 0.858), 0.35, 0.078, "跨 assay 规范方向证据", "1,936,706 条 evidence unit\n同 assay 聚合后再跨 assay 取中位数", face="#EEF4F7", edge="#8DA8B7", body_size=5.2)
    _box(ax, (0.57, 0.858), 0.35, 0.078, "固定 M10 清洗全集", "保留 Tier1/Tier2；清除蛋白/分子非法项\n排除方向冲突与高离散回归噪声\n最终 1,145,650 条", face="#EAF3F0", edge="#79A092", body_size=5.0)
    _arrow(ax, (0.43, 0.897), (0.57, 0.897))

    _stage_band(ax, 0.685, 0.135, "2", "先建立不可泄露的分组单位")
    _box(ax, (0.055, 0.705), 0.27, 0.075, "监督 anchor", "S300k 中通过清洗的 297,628 条\n完整可见组全部强制进入 train", face="#EEF1F7", edge="#8798B4")
    _box(ax, (0.365, 0.705), 0.27, 0.075, "规范模型输入组", "sequence + endpoint + A/B 分子\ncontext + fragment A/B；同时折叠 A↔B 反向等价", face="#F4F1EA", edge="#B39A70")
    _box(ax, (0.675, 0.705), 0.27, 0.075, "非 anchor", "848,022 条\n目标比例：75% / 10% / 15%", face="#F5F0F3", edge="#A58A9A")
    _arrow(ax, (0.745, 0.858), (0.50, 0.787))
    _arrow(ax, (0.365, 0.742), (0.325, 0.742))
    _arrow(ax, (0.635, 0.742), (0.675, 0.742))

    _stage_band(ax, 0.500, 0.17, "3", "按固定种子 20260803 构建 train／validation／test")
    _box(ax, (0.045, 0.525), 0.275, 0.095, "Train clean｜933,645", "anchor 297,628 + 非 anchor 636,017\n仅此分区参与梯度更新", face="#E9F0F6", edge="#718FA7")
    _box(ax, (0.362, 0.525), 0.275, 0.095, "Validation｜84,802", "先隔离 test 后，从剩余非 anchor\n按质量层×Ki/Kd×四分类稳定 IID 哈希\n用于早停、选权重与校准", face="#EEF5F7", edge="#87A7B6")
    _box(ax, (0.680, 0.525), 0.275, 0.095, "Test｜127,203", "group closure 顺序：多轴→序列簇→端点→骨架\n→context→replacement→assay；再补足\nTier1≥3,500、Kd≥10,000 并稳定哈希填满", face="#F8EFE8", edge="#C18A63", body_size=4.9)
    _arrow(ax, (0.19, 0.705), (0.18, 0.625))
    _arrow(ax, (0.81, 0.685), (0.50, 0.625))
    _arrow(ax, (0.81, 0.685), (0.82, 0.625))

    _stage_band(ax, 0.245, 0.24, "4", "在冻结 test 上派生允许重叠的八个能力场景；严格 cold 均相对 train∪validation")
    scene_positions = [(0.045 + col * 0.2375, 0.353 - row * 0.086) for row in range(2) for col in range(4)]
    for (scene, info), (x, y) in zip(SCENES.items(), scene_positions):
        n = int(manifest["scenario_statistics"][scene]["rows"])
        definition = textwrap.fill(FLOW_DEFINITIONS[scene], width=22, break_long_words=False)
        _box(ax, (x, y), 0.215, 0.068, info["short"] + f"｜{n:,}", definition, face="#F7F8F8", edge="#AEBBC1", title_size=5.8, body_size=5.0)
    _arrow(ax, (0.82, 0.525), (0.82, 0.465), color="#C18A63")
    ax.text(0.50, 0.255, "场景可重叠：正式能力报告使用 test_scenarios；互斥 primary 仅用于记账，八个 N 不可相加。", transform=ax.transAxes, ha="center", fontsize=5.3, color=MUTED)

    _stage_band(ax, 0.025, 0.205, "5", "审计、模型生命周期与冻结评价")
    _box(ax, (0.045, 0.080), 0.275, 0.095, "零泄露审计", "evidence ID、完整输入组、A/B 反向等价：\ntrain–val–test 两两交集均为 0\n各 cold 实体与 development 交集均为 0", face="#EAF3F0", edge="#79A092")
    _box(ax, (0.362, 0.080), 0.275, 0.095, "Checkpoint 生命周期", "M10 clean checkpoint：与 M12 test 交集 0，可初始化\n当前 M11 checkpoint：test 中 101,801 条见过，禁止用于 M12", face="#F8F0ED", edge="#B77C68")
    _box(ax, (0.680, 0.080), 0.275, 0.095, "冻结后逐场景评价", "回归：R²/MAE/RMSE/Spearman\n分类：macro-F1/MCC/每类指标；概率：NLL/ECE\n行级 + 场景实体 cluster bootstrap 95% CI", face="#EEF1F7", edge="#8798B4")
    _arrow(ax, (0.50, 0.245), (0.18, 0.180))
    _arrow(ax, (0.50, 0.245), (0.50, 0.180))
    _arrow(ax, (0.50, 0.245), (0.82, 0.180))
    ax.text(0.50, 0.045, "最终合同：训练只看 train；validation 可重复查看；test 标签只在架构、权重和校准全部冻结后解封。", transform=ax.transAxes, ha="center", fontsize=5.6, color=INK, fontweight="bold")
    save_figure(fig, output)
    plt.close(fig)


def write_selection_artifacts(
    selected: dict[str, list[SelectedCase]],
    diagnostics: dict[str, dict[str, int]],
    data_root: Path,
    output_root: Path,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for scene, cases in selected.items():
        for ordinal, case in enumerate(cases, 1):
            row = case.row
            rows.append(
                {
                    "scene": scene,
                    "scene_zh": SCENES[scene]["title"],
                    "case_number": ordinal,
                    "case_type": case.case_type,
                    "case_type_zh": CASE_TYPES[case.case_type]["label"],
                    "evidence_id": row["evidence_id"],
                    "target_chembl_id": row["target_chembl_id"],
                    "target_name": row["target_name"],
                    "standard_type": row["standard_type"],
                    "delta_pactivity": float(row["delta_pactivity"]),
                    "quality_tier": row["quality_tier"],
                    "fragment_a": row["fragment_a"],
                    "fragment_b": row["fragment_b"],
                    "context_smiles": row["context_smiles"],
                    "molecule_a_smiles": row["molecule_a_smiles"],
                    "molecule_b_smiles": row["molecule_b_smiles"],
                    "highlight_atom_count_a": len(case.highlight_a),
                    "highlight_atom_count_b": len(case.highlight_b),
                    "scenario_memberships": ";".join(case.scenario_memberships),
                    "source_scene_parquet": str(data_root / "test_scenarios" / f"{scene}.parquet"),
                }
            )
    pd.DataFrame(rows).to_csv(output_root / "selected_examples.csv", index=False, encoding="utf-8-sig")
    manifest_path = data_root / "manifest.json"
    payload = {
        "schema_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "seed": SEED,
        "m12_manifest": str(manifest_path),
        "m12_manifest_sha256": sha256_file(manifest_path),
        "selection_rules": {
            "per_scene": "显著降低、近似不变、显著提升各1例",
            "loss": "delta_pactivity < -1",
            "neutral": "-0.25 <= delta_pactivity <= 0.25",
            "gain": "delta_pactivity > 1",
            "ranking": "Tier1优先；接近±1.4/0优先；已用target降权；evidence_id稳定破平",
            "chemistry": "context+fragment按连接点标签重建并一一映射回母体；8–45重原子；被高亮fragment不超过16重原子",
            "diversity": "优先保证场景内target和replacement不同、跨场景evidence不重复",
        },
        "diagnostics": diagnostics,
        "selected_rows": len(rows),
        "selected_evidence_ids": [row["evidence_id"] for row in rows],
    }
    (output_root / "selection_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--figure-root", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    figure_root = args.figure_root.resolve()
    result_root = args.result_root.resolve()
    configure_matplotlib()
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    membership = _membership_lookup(data_root / "test_scenario_membership.parquet")
    selected, diagnostics = select_cases(data_root, membership)
    for scene, cases in selected.items():
        plot_scene_page(
            scene,
            cases,
            int(manifest["scenario_statistics"][scene]["rows"]),
            figure_root / scene,
        )
    plot_overview(selected, manifest, figure_root.parent / "m12_test_scenario_examples_overview")
    plot_workflow(manifest, figure_root.parent / "m12_split_workflow")
    write_selection_artifacts(selected, diagnostics, data_root, result_root)
    print(
        json.dumps(
            {
                "scene_pages": len(selected),
                "selected_cases": sum(len(value) for value in selected.values()),
                "figure_root": str(figure_root),
                "result_root": str(result_root),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
