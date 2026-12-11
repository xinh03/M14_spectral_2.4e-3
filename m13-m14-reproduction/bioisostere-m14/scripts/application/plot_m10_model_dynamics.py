#!/usr/bin/env python3
"""绘制 M10 数据策略消融和延长训练动力学（中文、可编辑矢量图）。"""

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
COLORS = {
    "blue": "#0F4D92",
    "blue2": "#5B7FCA",
    "teal": "#42949E",
    "red": "#B64342",
    "gray": "#A8A8A8",
    "dark": "#484878",
    "gold": "#D29B2D",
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


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.13, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=10)


def metric_row(label: str, key: str, summary_path: Path) -> dict:
    summary = read_json(summary_path)
    validation = summary["best_validation"]
    regression = validation["regression"]
    classification = validation["classification_nonconflict"]
    return {
        "配置": label,
        "配置键": key,
        "最佳轮次": int(summary["best_epoch"]),
        "R2": float(regression["r2"]),
        "MAE": float(regression["mae"]),
        "RMSE": float(regression["rmse"]),
        "Spearman": float(regression["spearman"]),
        "MCC": float(classification["mcc"]),
        "macro_F1": float(classification["macro_f1"]),
        "checkpoint_sha256": summary["best_checkpoint_sha256"],
    }


def build_tables(final_summary: Path, final_progress: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [
        metric_row(
            "M9 原始\n3轮",
            "m9_raw_3epoch",
            PROJECT_ROOT
            / "results/application/modeling/m9_multiscale/formal_identity_residual_warm_m8_single_gpu6_seed20260801/summary.json",
        ),
        metric_row(
            "清洗\n均匀3轮",
            "m10_clean_uniform_3epoch",
            PROJECT_ROOT
            / "results/application/modeling/m10_cleaning/clean_uniform_seed20260802/summary.json",
        ),
        metric_row(
            "清洗\n长尾3轮",
            "m10_bounded_tail_3epoch",
            PROJECT_ROOT
            / "results/application/modeling/m10_cleaning/clean_balanced_tail_seed20260802/summary.json",
        ),
        metric_row(
            "清洗+证据\n3轮",
            "m10_evidence_3epoch",
            PROJECT_ROOT
            / "results/application/modeling/m10_cleaning/clean_evidence_weighted_seed20260802/summary.json",
        ),
        metric_row(
            "清洗+证据\n延长训练",
            "m10_evidence_extended",
            final_summary,
        ),
    ]
    comparison = pd.DataFrame(rows)

    progress = read_json(final_progress)
    history_rows = []
    for item in progress["history"]:
        validation = item["validation"]
        regression = validation["regression"]
        classification = validation["classification_nonconflict"]
        history_rows.append(
            {
                "epoch": int(item["epoch"]),
                "train_loss": float(item["train_loss"]),
                "R2": float(regression["r2"]),
                "MAE": float(regression["mae"]),
                "RMSE": float(regression["rmse"]),
                "Spearman": float(regression["spearman"]),
                "MCC": float(classification["mcc"]),
                "macro_F1": float(classification["macro_f1"]),
            }
        )
    return comparison, pd.DataFrame(history_rows)


def plot(comparison: pd.DataFrame, history: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    x = np.arange(len(comparison))
    colors = [COLORS["gray"], COLORS["blue2"], COLORS["gold"], COLORS["teal"], COLORS["blue"]]

    ax = axes[0, 0]
    bars = ax.bar(x, comparison["R2"], color=colors)
    ax.set_xticks(x, comparison["配置"], rotation=18, ha="right")
    ax.set_ylim(0.40, max(0.50, comparison["R2"].max() + 0.015))
    ax.set(ylabel="IID validation R²", title="保守清洗需要足够训练预算")
    for bar, value in zip(bars, comparison["R2"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.0015, f"{value:.3f}", ha="center", fontsize=6)
    panel(ax, "a")

    ax = axes[0, 1]
    bars = ax.bar(x, comparison["MAE"], color=colors)
    ax.set_xticks(x, comparison["配置"], rotation=18, ha="right")
    ax.set_ylim(min(0.42, comparison["MAE"].min() - 0.01), 0.47)
    ax.set(ylabel="IID validation MAE", title="回归绝对误差（越低越好）")
    for bar, value in zip(bars, comparison["MAE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.001, f"{value:.3f}", ha="center", fontsize=6)
    panel(ax, "b")

    ax = axes[0, 2]
    width = 0.36
    ax.bar(x - width / 2, comparison["MCC"], width, label="MCC", color=COLORS["dark"])
    ax.bar(x + width / 2, comparison["macro_F1"], width, label="macro-F1", color=COLORS["teal"])
    ax.set_xticks(x, comparison["配置"], rotation=18, ha="right")
    ax.set_ylim(0.25, 0.60)
    ax.set(ylabel="四分类指标", title="长尾采样主要改善分类")
    ax.legend(fontsize=7)
    panel(ax, "c")

    ax = axes[1, 0]
    ax.plot(history["epoch"], history["R2"], marker="o", color=COLORS["blue"], label="R²")
    best_epoch = int(comparison.iloc[-1]["最佳轮次"])
    best_r2 = float(comparison.iloc[-1]["R2"])
    ax.scatter([best_epoch], [best_r2], s=45, color=COLORS["red"], zorder=3, label="冻结轮次")
    ax.axhline(float(comparison.iloc[0]["R2"]), color=COLORS["gray"], ls="--", lw=1, label="M9 基线")
    ax.set(xlabel="训练轮次", ylabel="IID validation R²", title="延长训练的回归动力学")
    ax.set_xticks(history["epoch"])
    ax.legend(fontsize=7)
    panel(ax, "d")

    ax = axes[1, 1]
    ax.plot(history["epoch"], history["MAE"], marker="o", color=COLORS["red"], label="MAE")
    ax.axhline(float(comparison.iloc[0]["MAE"]), color=COLORS["gray"], ls="--", lw=1, label="M9 基线")
    ax.set(xlabel="训练轮次", ylabel="IID validation MAE", title="误差仍在下降时不应早停")
    ax.set_xticks(history["epoch"])
    ax.legend(fontsize=7)
    panel(ax, "e")

    ax = axes[1, 2]
    label_offsets = [(-42, 10), (8, -2), (7, 3), (8, 9), (5, 4)]
    for idx, row in comparison.iterrows():
        ax.scatter(row["R2"], row["macro_F1"], s=55, color=colors[idx])
        ax.annotate(
            row["配置"].replace("\n", " "),
            (row["R2"], row["macro_F1"]),
            xytext=label_offsets[idx],
            textcoords="offset points",
            fontsize=6,
        )
    ax.set(xlabel="IID validation R²", ylabel="四分类 macro-F1", title="数据策略的回归—分类权衡")
    panel(ax, "f")

    fig.suptitle("图 6｜M10 数据策略消融与训练动力学", fontsize=12, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final-run",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m10_cleaning/clean_evidence_weighted_8epoch_seed20260802",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m10_data_cleaning/figures/figure_6_model_dynamics",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=PROJECT_ROOT
        / "results/application/modeling/m10_data_cleaning/figure_source_data",
    )
    parser.add_argument(
        "--font",
        type=Path,
        default=PROJECT_ROOT / "assets/fonts/NotoSansCJKsc-Regular.otf",
    )
    args = parser.parse_args()

    comparison, history = build_tables(args.final_run / "summary.json", args.final_run / "progress.json")
    args.source_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.source_dir / "figure_6_model_comparison.csv", index=False)
    history.to_csv(args.source_dir / "figure_6_training_history.csv", index=False)
    setup_style(args.font)
    plot(comparison, history, args.output)


if __name__ == "__main__":
    main()
