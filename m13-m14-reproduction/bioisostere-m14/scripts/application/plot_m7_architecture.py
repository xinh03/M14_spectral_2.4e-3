#!/usr/bin/env python3
"""绘制 M7 最终模型架构与权重审计图。

图形契约
--------
核心结论：M7 由两个冻结的外部编码器、一个 6.89M 参数的可训练双头网络和
三个等权 seed checkpoint 组成；checkpoint 文件大小不等于纯模型权重大小。
图形类型：schematic-led composite。
面板 a：端到端结构、共享权重、方向约束和两个预测头。
面板 b：M7 参数组成、冻结编码器规模和 checkpoint 文件组成。
输出：7.2 × 6.4 inch；SVG/PDF 保留可编辑文字，PNG 600 dpi。
完整性说明：全部数字来自最终配置和正式 checkpoint 审计，不使用示意数据。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUTPUT = Path("docs/figures/m7_model_architecture_and_weights")
AUDIT = Path("results/application/modeling/m7_graphmvp_cross_attention_4class/model_weight_audit.json")

COLORS = {
    "ink": "#263238",
    "muted": "#607D8B",
    "line": "#90A4AE",
    "input": "#EEF2F5",
    "frozen": "#DDE8F4",
    "frozen_edge": "#5D7896",
    "train": "#E8DFF0",
    "train_edge": "#745C84",
    "output": "#DDEEE8",
    "output_edge": "#4F7D6D",
    "accent": "#C96B4B",
    "head": "#F2E7D5",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "font.size": 6.5,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def validate_source_audit() -> None:
    """拒绝在权重工件变化后继续输出过期的硬编码示意数字。"""
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    checkpoints = audit["m7_checkpoints"]
    expected_hashes = {
        20260821: "c94d28c1074834e1e278896716465f0a908df90fd7874a3a5fa22abdc6403561",
        20260822: "e5ee9f1ffb0c35362bd2c3f4b235c913705f71d8222fc88ef933f4040eef8601",
        20260823: "ba56f6df71cbee257d9f5be5297f195cb285524d647e1c933e751488b29d1eab",
    }
    for checkpoint in checkpoints:
        seed = int(checkpoint["seed"])
        if checkpoint["sha256"] != expected_hashes[seed]:
            raise RuntimeError(f"seed={seed} checkpoint 已变化；请重新审计并更新架构图")
        if checkpoint["model_state"]["element_count"] != 6_887_846:
            raise RuntimeError(f"seed={seed} 参数量已变化；请更新架构图")
        if checkpoint["file_size_bytes"] != 82_721_038:
            raise RuntimeError(f"seed={seed} checkpoint 大小已变化；请更新架构图")
    if audit["graphmvp"]["parameter_count"] != 1_857_900:
        raise RuntimeError("GraphMVP 参数量已变化；请更新架构图")
    if audit["esm2"]["parameter_count"] != 33_500_401:
        raise RuntimeError("ESM-2 参数量已变化；请更新架构图")


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fill: str,
    edge: str,
    size: float = 6.1,
    weight: str = "normal",
    linestyle: str = "-",
    radius: float = 0.012,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=0.9,
        linestyle=linestyle,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        color=COLORS["ink"],
        fontsize=size,
        fontweight=weight,
        linespacing=1.22,
        zorder=3,
    )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str | None = None,
    linestyle: str = "-",
    mutation_scale: float = 7,
    connectionstyle: str = "arc3",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=0.85,
            color=color or COLORS["line"],
            linestyle=linestyle,
            connectionstyle=connectionstyle,
            shrinkA=2,
            shrinkB=2,
            zorder=1,
        )
    )


def draw_architecture(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 1.015, "a", fontsize=9, fontweight="bold", va="bottom")
    ax.text(
        0.032,
        1.015,
        "M7 GraphMVP–ESM-2 cross-attention architecture",
        fontsize=8.2,
        fontweight="bold",
        va="bottom",
        color=COLORS["ink"],
    )

    # Column labels.
    for x, label in [(0.065, "INPUTS"), (0.275, "FROZEN / CACHED"), (0.535, "TRAINABLE M7"), (0.790, "DIRECTIONAL HEAD"), (0.945, "OUTPUTS")]:
        ax.text(x, 0.962, label, ha="center", va="center", fontsize=5.6, color=COLORS["muted"], fontweight="bold")

    # Inputs.
    box(ax, 0.005, 0.710, 0.120, 0.095, "Molecule A\ncanonical SMILES", fill=COLORS["input"], edge=COLORS["line"])
    box(ax, 0.005, 0.540, 0.120, 0.095, "Molecule B\ncanonical SMILES", fill=COLORS["input"], edge=COLORS["line"])
    box(ax, 0.005, 0.302, 0.120, 0.095, "Protein sequence", fill=COLORS["input"], edge=COLORS["line"])
    box(ax, 0.005, 0.145, 0.120, 0.075, "Endpoint\nKi / Kd", fill=COLORS["input"], edge=COLORS["line"])

    # Frozen encoders.
    box(
        ax,
        0.175,
        0.635,
        0.185,
        0.205,
        "Shared GraphMVP\n5-layer GIN, 300 d\n1,857,900 parameters\n100% strict checkpoint load",
        fill=COLORS["frozen"],
        edge=COLORS["frozen_edge"],
        linestyle="--",
        size=5.9,
    )
    box(
        ax,
        0.175,
        0.485,
        0.185,
        0.095,
        "Local edit tokens\nMorgan r=2, 256 bit",
        fill=COLORS["frozen"],
        edge=COLORS["frozen_edge"],
        linestyle="--",
    )
    box(
        ax,
        0.175,
        0.270,
        0.185,
        0.120,
        "ESM-2 t12 / 35M\nmean + max → 2 × 480 d\n33,500,401 parameters",
        fill=COLORS["frozen"],
        edge=COLORS["frozen_edge"],
        linestyle="--",
        size=5.9,
    )

    # Trainable model.
    box(
        ax,
        0.415,
        0.676,
        0.175,
        0.125,
        "A projection + local tokens\nshared protein cross-attention\n1 layer, 8 heads, 384 d",
        fill=COLORS["train"],
        edge=COLORS["train_edge"],
        size=5.7,
    )
    box(
        ax,
        0.415,
        0.515,
        0.175,
        0.125,
        "B projection + local tokens\nshared protein cross-attention\n1 layer, 8 heads, 384 d",
        fill=COLORS["train"],
        edge=COLORS["train_edge"],
        size=5.7,
    )
    box(
        ax,
        0.415,
        0.285,
        0.175,
        0.115,
        "Protein Perceiver\n16 latents × 384 d\n2 pre-LN layers",
        fill=COLORS["train"],
        edge=COLORS["train_edge"],
    )
    box(
        ax,
        0.635,
        0.565,
        0.145,
        0.155,
        "Mask-aware pooling\n+ gated graph mean\n\nzA(P), zB(P)",
        fill=COLORS["train"],
        edge=COLORS["train_edge"],
    )
    box(
        ax,
        0.635,
        0.375,
        0.145,
        0.125,
        "Ordered pair feature\n[zA, zB, d, |d|,\nzA ⊙ zB, endpoint]\n1,936 d",
        fill=COLORS["train"],
        edge=COLORS["train_edge"],
        size=5.6,
    )
    box(
        ax,
        0.810,
        0.470,
        0.115,
        0.200,
        "Shared raw head\n1,936 → 384\n\ng(A,B), g(B,A)\nexact directional\nwrapper",
        fill=COLORS["head"],
        edge=COLORS["accent"],
        size=5.7,
    )
    box(
        ax,
        0.945,
        0.600,
        0.052,
        0.100,
        "ΔpAct.\nregression",
        fill=COLORS["output"],
        edge=COLORS["output_edge"],
        size=5.3,
    )
    box(
        ax,
        0.945,
        0.425,
        0.052,
        0.135,
        "4-class\nlogits\n[3,2,1,0]\nswap",
        fill=COLORS["output"],
        edge=COLORS["output_edge"],
        size=5.2,
    )

    # Connections.
    arrow(ax, (0.125, 0.758), (0.175, 0.758))
    arrow(ax, (0.125, 0.587), (0.175, 0.690), connectionstyle="arc3,rad=-0.08")
    arrow(ax, (0.125, 0.758), (0.175, 0.535), linestyle=":", connectionstyle="arc3,rad=-0.22")
    arrow(ax, (0.125, 0.587), (0.175, 0.530), linestyle=":")
    arrow(ax, (0.125, 0.350), (0.175, 0.330))
    arrow(ax, (0.125, 0.182), (0.635, 0.408), linestyle=":", connectionstyle="arc3,rad=-0.14")

    arrow(ax, (0.360, 0.755), (0.415, 0.744))
    arrow(ax, (0.360, 0.665), (0.415, 0.575))
    arrow(ax, (0.360, 0.535), (0.415, 0.725), linestyle=":", connectionstyle="arc3,rad=0.18")
    arrow(ax, (0.360, 0.535), (0.415, 0.565), linestyle=":")
    arrow(ax, (0.360, 0.330), (0.415, 0.342))
    arrow(ax, (0.502, 0.400), (0.502, 0.515))
    arrow(ax, (0.550, 0.400), (0.550, 0.676))
    arrow(ax, (0.590, 0.738), (0.635, 0.670))
    arrow(ax, (0.590, 0.578), (0.635, 0.615))
    arrow(ax, (0.708, 0.565), (0.708, 0.500))
    arrow(ax, (0.780, 0.438), (0.810, 0.535))
    arrow(ax, (0.925, 0.590), (0.945, 0.650), color=COLORS["output_edge"])
    arrow(ax, (0.925, 0.550), (0.945, 0.495), color=COLORS["output_edge"])

    ax.text(0.850, 0.435, "Δ = ½[g(A,B) − g(B,A)]", ha="center", va="top", fontsize=5.3, color=COLORS["accent"])
    ax.text(0.850, 0.405, "class logits are direction-equivariant", ha="center", va="top", fontsize=5.1, color=COLORS["accent"])
    ax.plot([0.175, 0.195], [0.160, 0.160], color=COLORS["frozen_edge"], linestyle="--", linewidth=1.0)
    ax.text(0.202, 0.160, "frozen encoder / offline cache", va="center", fontsize=5.3, color=COLORS["muted"])
    ax.plot([0.415, 0.435], [0.160, 0.160], color=COLORS["train_edge"], linewidth=1.1)
    ax.text(0.442, 0.160, "trainable in M7", va="center", fontsize=5.3, color=COLORS["muted"])
    ax.text(
        0.636,
        0.160,
        "Three seeds: separate checkpoints → calibrated probabilities → equal mean (1/3 each)",
        va="center",
        fontsize=5.3,
        color=COLORS["muted"],
    )


def draw_weight_audit(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 1.02, "b", fontsize=9, fontweight="bold", va="bottom")
    ax.text(0.032, 1.02, "Audited weights and checkpoint contents", fontsize=8.2, fontweight="bold", va="bottom", color=COLORS["ink"])

    # Trainable component stacked bar.
    labels = ["Protein Perceiver", "Cross-attention", "Head", "Knowledge gate", "Projections", "Pool + endpoint"]
    values = [3_741_312, 1_775_232, 745_733, 295_296, 329_856, 417]
    colors = ["#7B668C", "#947DA5", "#B09DBF", "#C9BDD2", "#DDD5E3", "#EFEAF2"]
    total = sum(values)
    x0, x1, y, h = 0.015, 0.585, 0.690, 0.120
    scale = (x1 - x0) / total
    left = x0
    for label, value, color in zip(labels, values, colors):
        width = value * scale
        ax.add_patch(Rectangle((left, y), width, h, facecolor=color, edgecolor="white", linewidth=0.5))
        if width > 0.055:
            ax.text(left + width / 2, y + h / 2, f"{value / 1e6:.3f}M", ha="center", va="center", fontsize=5.5, color=COLORS["ink"])
        left += width
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, facecolor="none", edgecolor=COLORS["train_edge"], linewidth=0.9))
    ax.text(x0, y + h + 0.055, "One M7 model: 6,887,846 trainable FP32 parameters (62 tensors; 27,551,384 raw tensor bytes)", fontsize=5.9, color=COLORS["ink"])

    # Compact legend for the stacked parameter bar.
    lx, ly = 0.015, 0.555
    for idx, (label, value, color) in enumerate(zip(labels, values, colors)):
        col = idx % 3
        row = idx // 3
        xx = lx + col * 0.19
        yy = ly - row * 0.085
        ax.add_patch(Rectangle((xx, yy), 0.014, 0.035, facecolor=color, edgecolor="none"))
        ax.text(xx + 0.019, yy + 0.017, f"{label}  {100 * value / total:.1f}%", va="center", fontsize=5.2, color=COLORS["muted"])

    # Checkpoint payload audit.
    cx, cw = 0.620, 0.365
    box(
        ax,
        cx,
        0.625,
        cw,
        0.185,
        "Each best.pt = 82,721,038 bytes\nmodel tensors: 27,551,384 B (33.3%)\nAdamW state: 55,103,016 B (66.6%)\nmetadata + serialization: 66,638 B (<0.1%)",
        fill="#F7F5F1",
        edge=COLORS["accent"],
        size=5.8,
    )
    ax.text(cx + cw / 2, 0.600, "Checkpoint size is not pure model-weight size", ha="center", va="top", fontsize=5.5, color=COLORS["accent"], fontweight="bold")

    # Frozen weights and ensemble accounting.
    box(
        ax,
        0.015,
        0.125,
        0.290,
        0.225,
        "Frozen GraphMVP\n1,857,900 parameters\ncheckpoint 7,462,512 B\nSHA-256 067c89d9…ee2",
        fill=COLORS["frozen"],
        edge=COLORS["frozen_edge"],
        linestyle="--",
        size=5.8,
    )
    box(
        ax,
        0.325,
        0.125,
        0.290,
        0.225,
        "Frozen ESM-2 t12/35M\n33,500,401 parameters\nsafetensors 134,025,332 B\nSHA-256 dc8d637c…51c",
        fill=COLORS["frozen"],
        edge=COLORS["frozen_edge"],
        linestyle="--",
        size=5.8,
    )
    box(
        ax,
        0.635,
        0.125,
        0.350,
        0.225,
        "Three-seed ensemble\n3 × 6,887,846 = 20,663,538 M7 parameter instances\nshared frozen encoders → 56,021,839 loaded parameters\nensemble weights: 1/3, 1/3, 1/3 (not validation-fitted)",
        fill=COLORS["output"],
        edge=COLORS["output_edge"],
        size=5.7,
    )
    ax.text(
        0.015,
        0.050,
        "External encoder weights are stored separately and are absent from best.pt; online inference must load them or use validated caches.",
        fontsize=5.5,
        color=COLORS["muted"],
        va="center",
    )


def main() -> None:
    validate_source_audit()
    configure()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 6.4))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.72, 1.0], hspace=0.10)
    draw_architecture(fig.add_subplot(grid[0]))
    draw_weight_audit(fig.add_subplot(grid[1]))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.965, bottom=0.045)
    fig.savefig(OUTPUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
