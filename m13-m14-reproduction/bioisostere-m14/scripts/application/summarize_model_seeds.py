#!/usr/bin/env python3
"""汇总预注册随机种子的 validation 指标；不读取 test 预测或 test 指标。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总同一冻结合同的多随机种子 validation 结果")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def nested(value: dict[str, Any], path: str) -> float:
    current: Any = value
    for part in path.split("."):
        current = current[part]
    return float(current)


def main() -> None:
    args = parse_args()
    records = [
        json.loads(line)
        for line in args.registry.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = []
    for run_id in args.run_id:
        matches = [record for record in records if record.get("run_id") == run_id]
        if len(matches) != 1 or matches[0].get("status") != "completed":
            raise RuntimeError(f"run_id={run_id} 必须恰好对应一个 completed 记录")
        selected.append(matches[0])
    if len(set(args.run_id)) != len(args.run_id):
        raise RuntimeError("run-id 不得重复")
    compatibility = [record["compatibility_hashes"] for record in selected]
    if any(value != compatibility[0] for value in compatibility[1:]):
        raise RuntimeError("多 seed 的 dataset/split/cache/config/features 合同不完全一致")
    observed_config_sha256 = hashlib.sha256(args.config.read_bytes()).hexdigest()
    if compatibility[0].get("config") != observed_config_sha256:
        raise RuntimeError("registry 的 config 哈希与当前汇总配置真实字节哈希不一致")
    seeds = [int(record["trainer_config"]["seed"]) for record in selected]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("多 seed 汇总出现重复随机种子")
    trainer_contracts = []
    for record in selected:
        contract = dict(record["trainer_config"])
        contract.pop("seed", None)
        trainer_contracts.append(contract)
    if any(value != trainer_contracts[0] for value in trainer_contracts[1:]):
        raise RuntimeError("多 seed 的训练超参数合同不完全一致")

    model_contracts = [record.get("model_metadata") for record in selected]
    if not model_contracts[0] or any(value != model_contracts[0] for value in model_contracts[1:]):
        raise RuntimeError("多 seed 的 architecture/model_metadata 合同不完全一致")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    expected_seeds = [int(value) for value in config["training"]["seed_list"]]
    if sorted(seeds) != sorted(expected_seeds):
        raise RuntimeError(
            f"汇总 seed 集合不是配置中预注册集合：observed={sorted(seeds)}, "
            f"expected={sorted(expected_seeds)}"
        )

    metric_paths = (
        "regression.r2",
        "regression.mae",
        "regression.rmse",
        "regression.spearman",
        "classification.accuracy",
        "classification.macro_f1",
        "classification.balanced_accuracy",
        "classification.mcc",
        "validation_composite",
    )
    per_run = []
    for record in selected:
        metrics = record["result"]["best_metrics"]
        checkpoint_path = Path(record["result"]["checkpoint_path"]).resolve()
        if not checkpoint_path.is_file():
            raise RuntimeError(f"run checkpoint 不存在：{checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        for field, observed, expected in (
            ("validation_metrics", checkpoint.get("validation_metrics"), metrics),
            (
                "compatibility_hashes",
                checkpoint.get("compatibility_hashes"),
                record["compatibility_hashes"],
            ),
            ("model_metadata", checkpoint.get("model_metadata"), record["model_metadata"]),
            ("trainer_config", checkpoint.get("trainer_config"), record["trainer_config"]),
        ):
            if json.dumps(observed, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise RuntimeError(f"checkpoint 与 registry 的 {field} 不一致")
        if int(checkpoint.get("best_epoch", -1)) != int(record["result"]["best_epoch"]):
            raise RuntimeError("checkpoint 与 registry 的 best_epoch 不一致")
        checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        per_run.append(
            {
                "run_id": record["run_id"],
                "seed": int(record["trainer_config"]["seed"]),
                "best_epoch_index_zero_based": int(record["result"]["best_epoch"]),
                "checkpoint": {
                    "path": str(checkpoint_path),
                    "sha256": checkpoint_sha256,
                    "size_bytes": checkpoint_path.stat().st_size,
                },
                "metrics": {path: nested(metrics, path) for path in metric_paths},
            }
        )
    aggregate = {}
    for path in metric_paths:
        values = [run["metrics"][path] for run in per_run]
        aggregate[path] = {
            "mean": mean(values),
            "sample_std": stdev(values) if len(values) > 1 else None,
            "minimum": min(values),
            "maximum": max(values),
        }

    gates = config["challenge_gates"]
    regression_pass = aggregate["regression.r2"]["mean"] >= float(
        gates["regression"]["minimum_r2"]
    )
    classification_pass = all(
        aggregate[path]["mean"] >= float(gates["classification"][field])
        for path, field in (
            ("classification.accuracy", "minimum_accuracy"),
            ("classification.macro_f1", "minimum_macro_f1"),
            ("classification.balanced_accuracy", "minimum_balanced_accuracy"),
            ("classification.mcc", "minimum_mcc"),
        )
    )
    required_splits = list(gates["must_pass_splits"])
    evaluated_splits = ["sequence_cluster_holdout"]
    missing_required_splits = sorted(set(required_splits).difference(evaluated_splits))
    # 本脚本只汇总 registry 中的 validation 指标，不读取或冒充其他发布证明。
    unverified_required_gates = [
        name
        for name, required in (
            ("calibration_gate", gates.get("require_calibration_gate")),
            ("all_leakage_checks", gates.get("require_all_leakage_checks")),
            ("baselines_and_ablations", gates.get("require_baselines_and_ablations")),
            (
                "raw_prediction_metric_recalculation",
                gates.get("require_raw_prediction_metric_recalculation"),
            ),
        )
        if required
    ]
    target_achieved = bool(
        len(per_run) >= int(gates["minimum_seed_count"])
        and not missing_required_splits
        and not unverified_required_gates
        and (regression_pass or classification_pass)
    )
    report = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_partition": "validation",
        "test_metrics_read": False,
        "selection_unit": "pre_registered_seed_set",
        "pre_registered_seeds": expected_seeds,
        "compatibility_hashes": compatibility[0],
        "per_run": per_run,
        "aggregate": aggregate,
        "challenge_gate": {
            "regression_pass": regression_pass,
            "classification_pass": classification_pass,
            "required_splits": required_splits,
            "evaluated_splits": evaluated_splits,
            "missing_required_splits": missing_required_splits,
            "unverified_required_gates": unverified_required_gates,
            "target_achieved": target_achieved,
            "test_opening_recommended": False,
            "reason_zh": (
                "严格验证门槛未全部通过；保持 test 封存并报告最佳诚实结果。"
                if not target_achieved
                else "仅表示 validation 挑战门槛通过；仍需校准、审计与一次性 test 门禁。"
            ),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rows = [
        "# 正式多随机种子验证汇总",
        "",
        "> 本报告只读取 validation 最佳 checkpoint 指标；未读取 test 标签、预测或指标。",
        "",
        "| Run | Seed | R² | Accuracy | Macro-F1 | Balanced accuracy | MCC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run in per_run:
        metric = run["metrics"]
        rows.append(
            f"| {run['run_id']} | {run['seed']} | {metric['regression.r2']:.6f} | "
            f"{metric['classification.accuracy']:.6f} | {metric['classification.macro_f1']:.6f} | "
            f"{metric['classification.balanced_accuracy']:.6f} | {metric['classification.mcc']:.6f} |"
        )
    rows.extend(["", "## 均值 ± 样本标准差", ""])
    for path in metric_paths:
        item = aggregate[path]
        rows.append(f"- `{path}`：{item['mean']:.6f} ± {item['sample_std']:.6f}")
    rows.extend(
        [
            "",
            "## 门槛结论",
            "",
            f"- 回归门槛通过：{str(regression_pass).lower()}",
            f"- 分类联合门槛通过：{str(classification_pass).lower()}",
            f"- 缺失的必过 split：{', '.join(missing_required_splits) or '无'}",
            f"- 本脚本未验证的必需门禁：{', '.join(unverified_required_gates) or '无'}",
            f"- 挑战目标达成：{str(target_achieved).lower()}",
            "- test 开启建议：false",
            "",
            report["challenge_gate"]["reason_zh"],
        ]
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
