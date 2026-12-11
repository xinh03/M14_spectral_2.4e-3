#!/usr/bin/env python3
"""绘制 M12 分区与多场景测试集审计图。

Figure contract
---------------
Core conclusion: M12 preserves an IID development split while replacing a mostly
transductive test with sufficiently large, entity-isolated capability slices.
Archetype: quantitative grid.
Backend: Python/matplotlib only.
Final size: 180 x 150 mm; editable SVG/PDF plus 600-dpi PNG.
Panels: a, partition sizes; b, scenario sizes versus recommended minima;
c, normalized partition composition; d, scenario overlap matrix.
Reviewer risks: scenario overlap must be visible; test enrichment must not be
misread as production prevalence; all n values come from frozen manifest data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SCENE_LABELS = {
    "iid_seen_node_edge": "IID seen-node edge",
    "sequence_cluster_cold": "Sequence-cluster cold",
    "endpoint_component_cold": "Endpoint-component cold",
    "molecule_scaffold_cold": "Molecule/scaffold cold",
    "context_cold": "Context cold",
    "replacement_cold": "Replacement cold",
    "assay_cold": "Assay cold",
    "multi_axis_cold": "Multi-axis cold",
}
MINIMUMS = {
    "iid_seen_node_edge": 50_000,
    "sequence_cluster_cold": 10_000,
    "endpoint_component_cold": 15_000,
    "molecule_scaffold_cold": 10_000,
    "context_cold": 10_000,
    "replacement_cold": 10_000,
    "assay_cold": 5_000,
    "multi_axis_cold": 3_000,
}
PARTITION_COLORS = {
    "train_clean": "#587A9A",
    "validation": "#86A7C0",
    "test": "#D59163",
}


def save_figure(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/application/m12/iid_dev_multiscenario_test/manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/figures/m12_split_audit"),
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(figsize=(7.0866, 5.9055), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.08, 1.22), height_ratios=(0.92, 1.08))

    # a | Partition sizes (hero summary)
    ax = fig.add_subplot(grid[0, 0])
    partition_order = ["train_clean", "validation", "test"]
    values = [manifest["partition_statistics"][name]["rows"] for name in partition_order]
    labels = ["Train", "Validation", "Test"]
    bars = ax.barh(labels[::-1], values[::-1], color=[PARTITION_COLORS[name] for name in partition_order[::-1]])
    ax.set_xlabel("Evidence units")
    ax.set_title("a  Frozen M12 partitions", loc="left", fontweight="bold")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values[::-1]):
        ax.text(
            value + max(values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,}",
            va="center",
            fontsize=6.5,
        )
    ax.text(
        0.01,
        -0.24,
        "Non-anchor target ratio: 75% train / 10% validation / 15% test",
        transform=ax.transAxes,
        fontsize=6.2,
        color="#4A4A4A",
    )

    # b | Scenario size against planned minimum.
    ax = fig.add_subplot(grid[0, 1])
    scene_order = list(SCENE_LABELS)
    counts = np.asarray([manifest["scenario_statistics"][name]["rows"] for name in scene_order])
    minimums = np.asarray([MINIMUMS[name] for name in scene_order])
    y = np.arange(len(scene_order))
    ax.barh(y, counts, color="#789F9C", alpha=0.92, height=0.7)
    ax.scatter(minimums, y, color="#A64B4B", marker="|", s=120, linewidth=1.4)
    ax.set_yticks(y, [SCENE_LABELS[name] for name in scene_order])
    ax.invert_yaxis()
    ax.set_xlabel("Test evidence units")
    ax.set_title("b  Capability-slice coverage", loc="left", fontweight="bold")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for index, value in enumerate(counts):
        ax.text(value + counts.max() * 0.012, index, f"{value:,}", va="center", fontsize=6.1)
    ax.text(
        0.99,
        1.01,
        "red ticks = recommended minimum",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color="#7D4141",
    )

    # c | Normalized composition; test enrichment is visible rather than hidden.
    ax = fig.add_subplot(grid[1, 0])
    composition_rows = []
    composition_labels = []
    categories = [
        ("quality_tier", "Tier1_internal", "Tier1"),
        ("endpoint", "KD", "Kd"),
        ("four_class", "delta_lt_minus_1", "D < -1"),
        ("four_class", "delta_minus_1_to_0", "-1 <= D < 0"),
        ("four_class", "delta_0_to_1", "0 <= D <= 1"),
        ("four_class", "delta_gt_1", "D > 1"),
    ]
    for partition in partition_order:
        observed = manifest["partition_statistics"][partition]
        composition_rows.append(
            [observed[group].get(key, 0) / observed["rows"] for group, key, _ in categories]
        )
        composition_labels.append({"train_clean": "Train", "validation": "Validation", "test": "Test"}[partition])
    composition = pd.DataFrame(
        composition_rows,
        index=composition_labels,
        columns=[label for _, _, label in categories],
    )
    sns.heatmap(
        composition * 100,
        ax=ax,
        cmap=sns.light_palette("#557C8A", as_cmap=True),
        annot=True,
        fmt=".0f",
        cbar_kws={"label": "Partition share (%)", "shrink": 0.72},
        linewidths=0.5,
        linecolor="white",
        annot_kws={"fontsize": 5.8},
    )
    ax.set_title("c  Label and evidence composition", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45)

    # d | Overlap is an explicit property of capability slices.
    ax = fig.add_subplot(grid[1, 1])
    raw = pd.DataFrame(manifest["scenario_overlap_matrix"]).reindex(index=scene_order, columns=scene_order)
    normalized = raw.div(np.diag(raw.to_numpy()), axis=0).fillna(0) * 100
    sns.heatmap(
        normalized,
        ax=ax,
        cmap=sns.light_palette("#A66A55", as_cmap=True),
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".0f",
        linewidths=0.45,
        linecolor="white",
        cbar_kws={"label": "Row-scene overlap (%)", "shrink": 0.72},
        annot_kws={"fontsize": 5.5},
    )
    short = [
        "IID",
        "Seq",
        "Endpoint",
        "Mol/scaf",
        "Context",
        "Replace",
        "Assay",
        "Multi",
    ]
    ax.set_xticklabels(short, rotation=45, ha="right")
    ax.set_yticklabels(short, rotation=0)
    ax.set_xlabel("Also belongs to column scene")
    ax.set_ylabel("Reference row scene")
    ax.set_title("d  Capability-slice overlap", loc="left", fontweight="bold")

    fig.suptitle(
        "M12 split audit: IID development monitoring with entity-isolated capability tests",
        x=0.01,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    save_figure(fig, args.output)
    plt.close(fig)
    print(json.dumps({"output": str(args.output), "formats": ["svg", "pdf", "png", "tiff"]}))


if __name__ == "__main__":
    main()
