#!/usr/bin/env python3
"""对照 M9/M10 在冻结历史能力集上的固定切片表现。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLICE_ORDER = [
    "all",
    "tier1",
    "tier2",
    "ki",
    "kd",
    "context_seen",
    "context_cold",
    "both_molecules_seen",
    "one_or_both_molecules_cold",
    "replacement_seen",
    "replacement_cold",
]
SLICE_LABELS = {
    "all": "全部",
    "tier1": "Tier1",
    "tier2": "Tier2",
    "ki": "Ki",
    "kd": "Kd",
    "context_seen": "context seen",
    "context_cold": "context cold",
    "both_molecules_seen": "两端分子均见",
    "one_or_both_molecules_cold": "至少一端分子未见",
    "replacement_seen": "replacement seen",
    "replacement_cold": "replacement cold",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def setup_style(font_path: Path) -> None:
    fm.fontManager.addfont(str(font_path))
    family = fm.FontProperties(fname=str(font_path)).get_name()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Arial", "DejaVu Sans"],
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


def extract(path: Path, model: str) -> pd.DataFrame:
    slices = read_json(path)["frozen_capability_test"]["slices_calibrated"]
    rows = []
    for key in SLICE_ORDER:
        value = slices[key]
        rows.append(
            {
                "model": model,
                "slice": key,
                "切片": SLICE_LABELS[key],
                "rows": int(value["rows"]),
                "R2": float(value["regression"]["r2"]),
                "MAE": float(value["regression"]["mae"]),
                "MCC": float(value["classification"]["mcc"]),
                "macro_F1": float(value["classification"]["macro_f1"]),
            }
        )
    return pd.DataFrame(rows)


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=10)


def grouped_barh(ax: plt.Axes, table: pd.DataFrame, metric: str, title: str) -> None:
    y = np.arange(len(SLICE_ORDER))
    width = 0.36
    m9 = table[table["model"] == "M9"].set_index("slice").loc[SLICE_ORDER]
    m10 = table[table["model"] == "M10"].set_index("slice").loc[SLICE_ORDER]
    ax.barh(y - width / 2, m9[metric], width, color="#A8A8A8", label="M9")
    ax.barh(y + width / 2, m10[metric], width, color="#0F4D92", label="M10")
    ax.set_yticks(y, [SLICE_LABELS[key] for key in SLICE_ORDER])
    ax.invert_yaxis()
    ax.axvline(0, color="#484878", lw=0.7)
    display_metric = {"R2": "R²", "macro_F1": "macro-F1"}.get(metric, metric)
    ax.set(xlabel=display_metric, title=title)
    ax.legend(fontsize=7, loc="lower right")


def plot(table: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), constrained_layout=True)
    grouped_barh(axes[0, 0], table, "R2", "冷启动回归仍是主要失败模式")
    panel(axes[0, 0], "a")
    grouped_barh(axes[0, 1], table, "MAE", "固定切片绝对误差")
    panel(axes[0, 1], "b")
    grouped_barh(axes[1, 0], table, "MCC", "四分类 MCC")
    panel(axes[1, 0], "c")
    grouped_barh(axes[1, 1], table, "macro_F1", "四分类 macro-F1")
    panel(axes[1, 1], "d")
    fig.suptitle("图 7｜冻结历史能力集：M9 与 M10 固定切片对照", fontsize=12, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m9",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m9_multiscale/formal_identity_residual_warm_m8_single_gpu6_seed20260801/capability_test/evaluation.json",
    )
    parser.add_argument(
        "--m10",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m10_cleaning/clean_evidence_weighted_8epoch_seed20260802/capability_test/evaluation.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m10_data_cleaning/figures/figure_7_capability_slices",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m10_data_cleaning/figure_source_data/figure_7_capability_slices.csv",
    )
    parser.add_argument(
        "--font",
        type=Path,
        default=PROJECT_ROOT / "assets/fonts/NotoSansCJKsc-Regular.otf",
    )
    args = parser.parse_args()

    table = pd.concat([extract(args.m9, "M9"), extract(args.m10, "M10")], ignore_index=True)
    args.source.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.source, index=False)
    setup_style(args.font)
    plot(table, args.output)


if __name__ == "__main__":
    main()
