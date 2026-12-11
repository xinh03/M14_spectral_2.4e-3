#!/usr/bin/env python3
"""分析 M11 训练期间用户要求的 interim test 快照，不参与模型选择。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


CLASS_ORDER = [
    "delta_lt_minus_1",
    "delta_minus_1_to_0",
    "delta_0_to_1",
    "delta_gt_1",
]
CLASS_ZH = {
    "delta_lt_minus_1": "Δ<-1",
    "delta_minus_1_to_0": "-1≤Δ<0",
    "delta_0_to_1": "0≤Δ≤1",
    "delta_gt_1": "Δ>1",
}


def finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def regression_metrics(frame: pd.DataFrame) -> dict[str, float | int | None]:
    truth = frame["true_delta_pactivity"].to_numpy(float)
    prediction = frame["predicted_delta_pactivity"].to_numpy(float)
    return {
        "rows": len(frame),
        "label_mean": float(truth.mean()),
        "label_std": float(truth.std(ddof=0)),
        "r2": finite(r2_score(truth, prediction)) if len(frame) >= 2 else None,
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(mean_squared_error(truth, prediction) ** 0.5),
        "spearman": finite(spearmanr(truth, prediction).statistic) if len(frame) >= 2 else None,
    }


def classification_metrics(frame: pd.DataFrame) -> dict[str, object]:
    valid = frame[(~frame["four_class_conflict"]) & (frame["true_delta_pactivity"] != 0)].copy()
    truth = valid["true_four_class"].map({name: index for index, name in enumerate(CLASS_ORDER)}).to_numpy(int)
    probabilities = valid[[f"probability_{name}" for name in CLASS_ORDER]].to_numpy(float)
    prediction = probabilities.argmax(axis=1)
    return {
        "rows": len(valid),
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "mcc": float(matthews_corrcoef(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro")),
        "per_class_f1": {
            CLASS_ZH[name]: float(value)
            for name, value in zip(
                CLASS_ORDER,
                f1_score(truth, prediction, labels=list(range(4)), average=None, zero_division=0),
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train = pq.read_table(
        args.train,
        columns=[
            "target_chembl_id",
            "sequence_sha256",
            "molecule_a_id",
            "molecule_b_id",
            "context_smiles",
            "undirected_replacement",
        ],
    ).to_pandas()
    test = pq.read_table(
        args.test,
        columns=[
            "evidence_id",
            "target_chembl_id",
            "sequence_sha256",
            "standard_type",
            "quality_tier",
            "molecule_a_id",
            "molecule_b_id",
            "context_smiles",
            "undirected_replacement",
        ],
    ).to_pandas()
    predictions = pq.read_table(args.predictions).to_pandas()
    frame = test.merge(predictions, on="evidence_id", how="inner", validate="one_to_one")
    if len(frame) != len(test):
        raise RuntimeError(f"测试预测未完整覆盖：{len(frame)} != {len(test)}")

    seen_targets = set(train["target_chembl_id"])
    seen_sequences = set(train["sequence_sha256"])
    seen_molecules = set(train["molecule_a_id"]) | set(train["molecule_b_id"])
    seen_contexts = set(train["context_smiles"])
    seen_replacements = set(train["undirected_replacement"])
    frame["target_seen"] = frame["target_chembl_id"].isin(seen_targets)
    frame["sequence_seen"] = frame["sequence_sha256"].isin(seen_sequences)
    frame["both_molecules_seen"] = frame["molecule_a_id"].isin(seen_molecules) & frame["molecule_b_id"].isin(seen_molecules)
    frame["context_seen"] = frame["context_smiles"].isin(seen_contexts)
    frame["replacement_seen"] = frame["undirected_replacement"].isin(seen_replacements)

    slices = {
        "全部": np.ones(len(frame), dtype=bool),
        "Tier1": frame["quality_tier"].eq("Tier1_internal"),
        "Tier2": frame["quality_tier"].eq("Tier2_local_not_Tier1"),
        "Ki": frame["standard_type"].str.upper().eq("KI"),
        "Kd": frame["standard_type"].str.upper().eq("KD"),
        "target seen": frame["target_seen"],
        "target cold": ~frame["target_seen"],
        "sequence seen": frame["sequence_seen"],
        "sequence cold": ~frame["sequence_seen"],
        "context seen": frame["context_seen"],
        "context cold": ~frame["context_seen"],
        "两端分子均见": frame["both_molecules_seen"],
        "至少一端分子未见": ~frame["both_molecules_seen"],
        "replacement seen": frame["replacement_seen"],
        "replacement cold": ~frame["replacement_seen"],
    }
    rows = []
    detailed = {}
    for name, mask in slices.items():
        subset = frame.loc[np.asarray(mask)]
        if len(subset) < 2:
            continue
        regression = regression_metrics(subset)
        classification = classification_metrics(subset)
        detailed[name] = {"regression": regression, "classification_nonconflict": classification}
        rows.append(
            {
                "切片": name,
                "N": regression["rows"],
                "分类自洽N": classification["rows"],
                "标签标准差": regression["label_std"],
                "R2": regression["r2"],
                "MAE": regression["mae"],
                "RMSE": regression["rmse"],
                "Spearman": regression["spearman"],
                "MCC": classification["mcc"],
                "macro_F1": classification["macro_f1"],
            }
        )
    slice_table = pd.DataFrame(rows)
    slice_table.to_csv(args.output / "slice_metrics.csv", index=False)

    class_rows = []
    for class_name in CLASS_ORDER:
        subset = frame[frame["true_four_class"] == class_name]
        metrics = regression_metrics(subset)
        class_rows.append({"类别": CLASS_ZH[class_name], **metrics})
    class_table = pd.DataFrame(class_rows)
    class_table.to_csv(args.output / "true_class_regression_metrics.csv", index=False)

    cold_overlap = pd.DataFrame(
        [
            {
                "集合": "context cold",
                "N": int((~frame["context_seen"]).sum()),
                "两端分子均见比例": float(frame.loc[~frame["context_seen"], "both_molecules_seen"].mean()),
                "replacement seen比例": float(frame.loc[~frame["context_seen"], "replacement_seen"].mean()),
            },
            {
                "集合": "至少一端分子未见",
                "N": int((~frame["both_molecules_seen"]).sum()),
                "context seen比例": float(frame.loc[~frame["both_molecules_seen"], "context_seen"].mean()),
                "replacement seen比例": float(frame.loc[~frame["both_molecules_seen"], "replacement_seen"].mean()),
            },
            {
                "集合": "replacement cold",
                "N": int((~frame["replacement_seen"]).sum()),
                "context seen比例": float(frame.loc[~frame["replacement_seen"], "context_seen"].mean()),
                "两端分子均见比例": float(frame.loc[~frame["replacement_seen"], "both_molecules_seen"].mean()),
            },
        ]
    )
    cold_overlap.to_csv(args.output / "cold_slice_overlap.csv", index=False)

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    report = {
        "schema_version": "1.0.0",
        "status": "interim_test_user_requested_training_continues",
        "selection_use": "forbidden; do not change training, early stopping, architecture, or hyperparameters from these results",
        "checkpoint": evaluation["checkpoint"],
        "checkpoint_sha256": evaluation["checkpoint_sha256"],
        "checkpoint_epoch": 147,
        "test_rows": len(frame),
        "temperature": evaluation["calibration"]["temperature"],
        "temperature_fit": evaluation["calibration"]["temperature_fit"],
        "probability_metrics_nonconflict": evaluation["frozen_capability_test"]["calibrated_nonconflict"]["probability"],
        "slices": detailed,
        "true_class_regression": class_rows,
        "cold_slice_overlap": json.loads(
            cold_overlap.to_json(orient="records", force_ascii=False)
        ),
    }
    (args.output / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "rows": len(frame), "slices": len(detailed)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
