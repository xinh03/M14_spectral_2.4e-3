#!/usr/bin/env python3
"""绘制 LightGBM/TabPFN 搜索与收敛动力学，不读取 test。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制表格模型训练动力学")
    parser.add_argument("--lightgbm-result", type=Path, required=True)
    parser.add_argument("--tabpfn-regression-result", type=Path, required=True)
    parser.add_argument("--tabpfn-classification-result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def save_figure(fig: plt.Figure, output: Path) -> None:
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_lightgbm(data: dict, result_path: Path, output: Path) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    summary: dict[str, dict] = {}
    for column, task in enumerate(("regression", "classification")):
        records = data.get("search_records", {}).get(task)
        if records is None:
            search_path = result_path.parent / f"{task}_search_trials.json"
            records = json.loads(search_path.read_text(encoding="utf-8"))
        if records:
            records = sorted(records, key=lambda item: item["trial"])
            axes[0, column].plot(
                [item["trial"] for item in records],
                [item["score"] for item in records],
                "o-",
                linewidth=1.3,
            )
            axes[0, column].set_xlabel("Optuna trial")
            axes[0, column].set_ylabel("R2" if task == "regression" else "selection score")
            axes[0, column].set_title(f"LightGBM {task}: hyperparameter search")
        dynamics = data["final_dynamics"][task]
        history = dynamics["history"]
        metric = "l2" if task == "regression" else "multi_logloss"
        train_values = np.asarray(history["train"][metric], dtype=float)
        validation_values = np.asarray(history["validation"][metric], dtype=float)
        steps = np.arange(1, len(validation_values) + 1)
        axes[1, column].plot(steps, train_values, label="train", linewidth=1.2)
        axes[1, column].plot(steps, validation_values, label="validation", linewidth=1.2)
        axes[1, column].axvline(dynamics["best_iteration"], color="black", linestyle="--", linewidth=1)
        axes[1, column].set_xlabel("Boosting iteration")
        axes[1, column].set_ylabel(metric)
        axes[1, column].set_title(f"best iteration = {dynamics['best_iteration']}")
        axes[1, column].legend(frameon=False)
        cap = int(data["search_contract"]["num_boost_round"])
        summary[task] = {
            "best_iteration": int(dynamics["best_iteration"]),
            "round_cap": cap,
            "best_iteration_fraction": float(dynamics["best_iteration"] / cap),
            "hit_or_near_cap": bool(dynamics["best_iteration"] / cap >= 0.95),
            "validation_metric_at_best": float(validation_values[dynamics["best_iteration"] - 1]),
            "validation_metric_at_last_recorded": float(validation_values[-1]),
        }
    save_figure(fig, output / "lightgbm_search_and_learning_curves")
    return summary


def plot_tabpfn(regression: dict, classification: dict, output: Path) -> dict:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    summary: dict[str, dict] = {}
    for row, (task, data) in enumerate(
        (("regression", regression), ("classification", classification))
    ):
        records = data["search_records"]
        context = [item for item in records if item["stage"] == "context_scaling"]
        feature = [item for item in records if item["stage"] in {"context_scaling", "feature_scaling"}]
        budget = [item for item in records if item["stage"] == "inference_budget_search"]
        axes[row, 0].plot(
            [item["context_rows"] for item in context], [item["score"] for item in context], "o-"
        )
        axes[row, 0].set_xscale("log")
        axes[row, 0].set_xlabel("Context rows")
        axes[row, 0].set_ylabel("R2" if task == "regression" else "selection score")
        axes[row, 1].scatter(
            [item["feature_width"] for item in feature], [item["score"] for item in feature], s=35
        )
        axes[row, 1].set_xlabel("Feature width")
        axes[row, 1].set_ylabel("score")
        for temperature in sorted({item["softmax_temperature"] for item in budget}):
            subset = [
                item
                for item in budget
                if item["softmax_temperature"] == temperature
                and not item["balance_probabilities"]
                and not item["average_before_softmax"]
            ]
            axes[row, 2].plot(
                [item["n_estimators"] for item in subset],
                [item["score"] for item in subset],
                "o-",
                label=f"T={temperature}",
            )
        axes[row, 2].set_xlabel("Ensemble estimators")
        axes[row, 2].set_ylabel("score")
        axes[row, 2].legend(frameon=False)
        best = data["selected_configuration"]
        summary[task] = {
            "candidate_count": len(records),
            "best_context_rows": int(best["context_rows"]),
            "best_feature_width": int(best["feature_width"]),
            "best_n_estimators": int(best["n_estimators"]),
            "best_temperature": float(best["softmax_temperature"]),
            "search_best_score": float(best["score"]),
            "final_seed_scores": [float(item["score"]) for item in data["final_seed_records"]],
            "ensemble_score": float(data["ensemble_score"]),
        }
    axes[0, 0].set_title("TabPFN context scaling")
    axes[0, 1].set_title("TabPFN feature scaling")
    axes[0, 2].set_title("TabPFN inference budget")
    save_figure(fig, output / "tabpfn_scaling_and_inference_dynamics")
    return summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lightgbm = json.loads(args.lightgbm_result.read_text(encoding="utf-8"))
    regression = json.loads(args.tabpfn_regression_result.read_text(encoding="utf-8"))
    classification = json.loads(args.tabpfn_classification_result.read_text(encoding="utf-8"))
    summary = {
        "lightgbm": plot_lightgbm(lightgbm, args.lightgbm_result, args.output_dir),
        "tabpfn": plot_tabpfn(regression, classification, args.output_dir),
        "test_partition_opened": False,
        "test_labels_read": False,
    }
    (args.output_dir / "dynamics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
