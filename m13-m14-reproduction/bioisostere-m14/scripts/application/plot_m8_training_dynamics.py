#!/usr/bin/env python3
"""从正式 summary.json 绘制 M8 训练动力学与 M7 参照。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "results" / "application" / "modeling" / "m8_bidirectional_fragment"
OUTPUT = ROOT / "docs" / "figures" / "m8_training_dynamics"
SOURCE_DATA = RUN_ROOT / "formal_training_dynamics.csv"
RUNS = {
    "L3 · LR 3e−4": RUN_ROOT / "formal_l3_lr3e4_seed20260831" / "summary.json",
    "L3 · LR 1e−4": RUN_ROOT / "formal_l3_lr1e4_seed20260831" / "summary.json",
    "L3 · differential LR": RUN_ROOT / "formal_l3_difflr_seed20260831" / "summary.json",
    "L2 · selected LR": RUN_ROOT / "formal_l2_selected_seed20260831" / "summary.json",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def load_rows():
    rows = []
    for label, path in RUNS.items():
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        for record in summary["history"]:
            validation = record["validation"]
            rows.append({
                "run": label,
                "epoch": record["epoch"],
                "train_loss": record["train_loss"],
                "validation_r2": validation["regression"]["r2"],
                "validation_mae": validation["regression"]["mae"],
                "validation_mcc": validation["classification_nonconflict"]["mcc"],
                "validation_macro_f1": validation["classification_nonconflict"]["macro_f1"],
                "validation_rows": validation["rows"],
            })
    if not rows:
        raise RuntimeError("没有找到已完成的 M8 正式 summary.json")
    return rows


def main() -> None:
    rows = load_rows()
    SOURCE_DATA.parent.mkdir(parents=True, exist_ok=True)
    with SOURCE_DATA.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    palette = ["#496F8A", "#B36B45", "#638C6D", "#8B6A9E"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    panels = [
        ("train_loss", "Training objective", None),
        ("validation_r2", "Validation R²", "higher"),
        ("validation_mae", "Validation MAE", "lower"),
        ("validation_macro_f1", "Validation four-class macro-F1", "higher"),
    ]
    labels = list(dict.fromkeys(row["run"] for row in rows))
    for panel_label, (axis, (key, ylabel, direction)) in zip("abcd", zip(axes.flat, panels)):
        for index, label in enumerate(labels):
            selected = [row for row in rows if row["run"] == label]
            axis.plot(
                [row["epoch"] for row in selected],
                [row[key] for row in selected],
                marker="o", markersize=3.2, linewidth=1.3,
                color=palette[index], label=label,
            )
        if key == "validation_r2":
            axis.axhline(0.4202384614, color="#777777", linewidth=0.9, linestyle="--")
            axis.text(1.05, 0.422, "M7 single-model", fontsize=5.5, color="#555555", va="bottom")
            axis.axhline(0.4340, color="#AAAAAA", linewidth=0.8, linestyle=":")
            axis.text(1.05, 0.436, "M7 ensemble", fontsize=5.5, color="#777777", va="bottom")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
        axis.text(-0.14, 1.04, panel_label, transform=axis.transAxes, fontweight="bold", fontsize=8)
        if direction:
            axis.text(0.98, 0.04, f"{direction} is better", transform=axis.transAxes, ha="right", fontsize=5.5, color="#6B7280")
    axes[0, 0].legend(frameon=False, fontsize=6, loc="upper right")
    fig.suptitle("M8 optimization dynamics on the unchanged S300k / 104,610 validation split", fontsize=8.5, fontweight="bold")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
