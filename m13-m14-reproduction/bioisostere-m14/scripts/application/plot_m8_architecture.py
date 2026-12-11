#!/usr/bin/env python3
"""绘制 M8 双向分子—蛋白—fragment 模型架构图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "figures" / "m8_bidirectional_fragment_architecture"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 6.5,
    "axes.linewidth": 0.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

COLORS = {
    "protein": "#8DB6D9",
    "ligand_a": "#E6A57E",
    "ligand_b": "#83B89A",
    "interaction": "#C2AFD3",
    "fragment": "#E4C46B",
    "neutral": "#E9ECEF",
    "dark": "#263238",
    "regression": "#547CA5",
    "classification": "#A86578",
}


def box(ax, xy, width, height, text, color, *, size=6.2, lw=0.8, rounded=0.02):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={rounded}",
        facecolor=color,
        edgecolor=COLORS["dark"],
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=size)
    return patch


def arrow(ax, start, end, *, color=None, style="-|>", lw=0.9, curve=0.0, dashed=False):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=8,
        linewidth=lw,
        color=color or COLORS["dark"],
        linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(patch)
    return patch


def panel_label(ax, label):
    ax.text(-0.02, 1.02, label, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom")


def main() -> None:
    fig = plt.figure(figsize=(7.2, 7.25), constrained_layout=False)
    grid = fig.add_gridspec(3, 2, height_ratios=[0.75, 2.25, 1.35], hspace=0.22, wspace=0.18)

    ax_a = fig.add_subplot(grid[0, :])
    ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1); ax_a.axis("off"); panel_label(ax_a, "a")
    box(ax_a, (0.02, 0.2), 0.18, 0.58, "Frozen pair record\nA, B, context\nΔpActivity = B − A", COLORS["neutral"])
    box(ax_a, (0.27, 0.2), 0.18, 0.58, "GraphMVP atoms\nA/B: N × 300\nshared encoder", COLORS["ligand_a"])
    box(ax_a, (0.52, 0.2), 0.18, 0.58, "ESM-2 pooled\nmean/max: 2 × 480\nprotein sequence", COLORS["protein"])
    box(ax_a, (0.77, 0.2), 0.20, 0.58, "Derived only\nbonds + fragment mask\nlabels/splits unchanged", COLORS["fragment"])
    for left, right in ((0.20, 0.27), (0.45, 0.52), (0.70, 0.77)):
        arrow(ax_a, (left, 0.49), (right, 0.49))

    ax_b = fig.add_subplot(grid[1, :])
    ax_b.set_xlim(0, 1); ax_b.set_ylim(0, 1); ax_b.axis("off"); panel_label(ax_b, "b")
    ax_b.text(0.5, 0.98, "Bidirectional molecule–protein interaction layer (shared across A/B)", ha="center", va="top", fontsize=7.2, fontweight="bold")
    box(ax_b, (0.02, 0.61), 0.15, 0.15, "A atom tokens\nNₐ × 384", COLORS["ligand_a"])
    box(ax_b, (0.02, 0.22), 0.15, 0.15, "B atom tokens\nNᵦ × 384", COLORS["ligand_b"])
    box(ax_b, (0.22, 0.61), 0.14, 0.15, "Masked pool\ngₐ", COLORS["ligand_a"])
    box(ax_b, (0.22, 0.22), 0.14, 0.15, "Masked pool\ngᵦ", COLORS["ligand_b"])
    box(ax_b, (0.42, 0.41), 0.16, 0.17, "Protein latents\n16 × 384", COLORS["protein"])
    box(ax_b, (0.42, 0.70), 0.16, 0.15, "Ligands read protein\nQ = [gₐ,gᵦ]", COLORS["interaction"])
    box(ax_b, (0.42, 0.13), 0.16, 0.15, "Protein reads ligands\nQ = protein", COLORS["interaction"])
    box(ax_b, (0.64, 0.41), 0.16, 0.17, "Updated protein\nfeeds back to gₐ/gᵦ", COLORS["protein"])
    box(ax_b, (0.84, 0.61), 0.14, 0.15, "Broadcast gₐ\n+ bond MPNN", COLORS["ligand_a"])
    box(ax_b, (0.84, 0.22), 0.14, 0.15, "Broadcast gᵦ\n+ bond MPNN", COLORS["ligand_b"])
    arrow(ax_b, (0.17, 0.685), (0.22, 0.685)); arrow(ax_b, (0.17, 0.295), (0.22, 0.295))
    arrow(ax_b, (0.36, 0.685), (0.42, 0.775)); arrow(ax_b, (0.36, 0.295), (0.42, 0.205))
    arrow(ax_b, (0.50, 0.58), (0.50, 0.70)); arrow(ax_b, (0.50, 0.41), (0.50, 0.28))
    arrow(ax_b, (0.58, 0.205), (0.64, 0.465)); arrow(ax_b, (0.58, 0.775), (0.64, 0.535))
    arrow(ax_b, (0.80, 0.50), (0.84, 0.685)); arrow(ax_b, (0.80, 0.50), (0.84, 0.295))
    arrow(ax_b, (0.91, 0.76), (0.095, 0.76), curve=0.18, dashed=True, color="#6B7280")
    arrow(ax_b, (0.91, 0.22), (0.095, 0.22), curve=-0.18, dashed=True, color="#6B7280")
    ax_b.text(0.5, 0.025, "Repeat L = 2 or 3 layers; no fixed protein-only or ligand-only Q/K role", ha="center", color="#4B5563", fontsize=6.2)

    ax_c = fig.add_subplot(grid[2, 0])
    ax_c.set_xlim(0, 1); ax_c.set_ylim(0, 1); ax_c.axis("off"); panel_label(ax_c, "c")
    box(ax_c, (0.02, 0.66), 0.24, 0.20, "Select all A\nfragment atoms", COLORS["ligand_a"], size=5.2)
    box(ax_c, (0.02, 0.12), 0.24, 0.20, "Select all B\nfragment atoms", COLORS["ligand_b"], size=5.2)
    box(ax_c, (0.35, 0.36), 0.30, 0.26, "Shared bidirectional\nfragment cross-attention\n(atom level)", COLORS["fragment"], size=5.0)
    box(ax_c, (0.74, 0.66), 0.24, 0.20, "Pool all A atoms\ninto fₐ", COLORS["ligand_a"], size=5.2)
    box(ax_c, (0.74, 0.12), 0.24, 0.20, "Pool all B atoms\ninto fᵦ", COLORS["ligand_b"], size=5.2)
    arrow(ax_c, (0.26, 0.76), (0.35, 0.55)); arrow(ax_c, (0.26, 0.22), (0.35, 0.43))
    arrow(ax_c, (0.65, 0.55), (0.74, 0.76)); arrow(ax_c, (0.65, 0.43), (0.74, 0.22))

    ax_d = fig.add_subplot(grid[2, 1])
    ax_d.set_xlim(0, 1); ax_d.set_ylim(0, 1); ax_d.axis("off"); panel_label(ax_d, "d")
    box(ax_d, (0.02, 0.56), 0.37, 0.28, "Ordered pair features\n[fₐ, fᵦ, fᵦ−fₐ, |·|, fₐ⊙fᵦ]\n+ Ki/Kd embedding", COLORS["neutral"], size=5.2)
    box(ax_d, (0.54, 0.65), 0.44, 0.19, "Regression head\nŷ(B,A) = −ŷ(A,B)\nMAE / R²", COLORS["regression"], size=5.2)
    box(ax_d, (0.54, 0.27), 0.44, 0.25, "Four-class head\n<−1 | [−1,0) | [0,1] | >1\nswap permutation [3,2,1,0]", COLORS["classification"], size=5.0)
    arrow(ax_d, (0.39, 0.70), (0.54, 0.74)); arrow(ax_d, (0.39, 0.63), (0.54, 0.40))
    ax_d.text(0.50, 0.10, "Final prediction uses fragment embeddings only", ha="center", color="#4B5563", fontsize=5.4)

    fig.suptitle("M8 | Bidirectional molecular cross-attention with fragment-level prediction", y=0.995, fontsize=9, fontweight="bold")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
