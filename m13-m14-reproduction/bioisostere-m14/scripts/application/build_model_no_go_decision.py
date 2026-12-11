#!/usr/bin/env python3
"""由正式 validation 汇总生成机器可读 no-go 决策；绝不读取 test 产物。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 validation futility 的模型 no-go 决策")
    parser.add_argument("--seed-summary", type=Path, required=True)
    parser.add_argument("--independent-audit", type=Path, required=True)
    parser.add_argument("--model-card", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.seed_summary.read_text(encoding="utf-8"))
    audit = json.loads(args.independent_audit.read_text(encoding="utf-8"))
    if summary.get("evaluation_partition") != "validation" or summary.get(
        "test_metrics_read"
    ) is not False:
        raise RuntimeError("seed summary 不是 validation-only 合同")
    if summary.get("challenge_gate", {}).get("target_achieved") is not False:
        raise RuntimeError("仅允许为明确失败的 validation 汇总生成 no-go")
    if len(summary.get("per_run", [])) != len(summary.get("pre_registered_seeds", [])):
        raise RuntimeError("预注册 seed 尚未全部完成，拒绝生成最终 no-go 决策")
    if audit.get("status") != "passed" or audit.get("failed_check_ids"):
        raise RuntimeError("独立 split/cache audit 未通过")
    decision = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "no_go",
        "model_status": "rejected_for_serving",
        "reason_code": "validation_futility",
        "reason_zh": "预注册严格冷启动 validation 门槛未通过；测试集继续封存。",
        "completed_seed_count": len(summary.get("per_run", [])),
        "pre_registered_seeds": summary.get("pre_registered_seeds"),
        "validation_aggregate": summary.get("aggregate"),
        "challenge_gate": summary.get("challenge_gate"),
        "calibration_status": "not_run_due_to_validation_futility",
        "test_status": "not_run_due_to_validation_futility",
        "test_metrics_read": False,
        "test_authorization_created": False,
        "serving_status": "disabled",
        "historical_statistics_status": "available",
        "artifacts": {
            "seed_summary": {
                "path": str(args.seed_summary.resolve()),
                "sha256": sha256_file(args.seed_summary),
            },
            "independent_audit": {
                "path": str(args.independent_audit.resolve()),
                "sha256": sha256_file(args.independent_audit),
            },
            "model_card": {
                "path": str(args.model_card.resolve()),
                "sha256": sha256_file(args.model_card),
            },
        },
        "claim_boundary_zh": (
            "这是验证失败与拒绝发布的机器记录，不是达标模型、真实药化成功案例、"
            "真人同行评议或实验验证。"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(decision, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
