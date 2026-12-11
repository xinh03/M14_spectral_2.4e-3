#!/usr/bin/env python3
"""原子冻结唯一模型候选，或只读验证已冻结候选。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from bioisostere_pipeline.modeling.lifecycle import (
    ModelLifecycleError,
    freeze_model_candidate,
    verify_frozen_candidate,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="原子冻结模型候选，封存 test 首次访问所需全部哈希")
    parser.add_argument("--output", type=Path, required=True, help="不可覆盖的冻结候选 manifest")
    parser.add_argument("--verify-only", action="store_true", help="仅验证 --output，不创建文件")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--feature-cache-manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--independent-audit", type=Path)
    parser.add_argument(
        "--lifecycle-root",
        type=Path,
        help="可选一致性断言；实际路径必须由冻结资产共同项目根确定性派生",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        action="append",
        help="纳入冻结哈希的源码根；可重复，默认覆盖建模源码和应用脚本",
    )
    parser.add_argument(
        "--test-access-ledger",
        type=Path,
        help="可选一致性断言；不得偏离 lifecycle-root 派生的 canonical ledger",
    )
    parser.add_argument("--candidate-reason-zh", help="仅基于验证集作出的候选选择理由")
    parser.add_argument(
        "--validation-metrics-json",
        type=Path,
        help="可选；必须与 checkpoint 中 validation_metrics 完全一致",
    )
    return parser


def _required(args: argparse.Namespace, field: str, flag: str):
    value = getattr(args, field)
    if value is None:
        raise ModelLifecycleError(f"非 verify-only 模式必须提供 {flag}")
    return value


def main() -> None:
    args = _parser().parse_args()
    try:
        if args.verify_only:
            manifest = verify_frozen_candidate(args.output)
            result = {
                "验证结果": "通过",
                "candidate_id": manifest["candidate_id"],
                "split_id": manifest["split_manifest"]["split_id"],
                "状态": manifest["status"],
            }
        else:
            metrics = None
            if args.validation_metrics_json is not None:
                loaded = json.loads(args.validation_metrics_json.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ModelLifecycleError("验证指标 JSON 顶层必须是对象")
                metrics = loaded.get("validation_metrics", loaded)
                if not isinstance(metrics, dict):
                    raise ModelLifecycleError("validation_metrics 必须是对象")
            roots = args.source_root or [
                PROJECT_ROOT / "src/bioisostere_pipeline/modeling",
                PROJECT_ROOT / "scripts/application",
            ]
            result = freeze_model_candidate(
                checkpoint_path=_required(args, "checkpoint", "--checkpoint"),
                dataset_path=_required(args, "dataset", "--dataset"),
                split_manifest_path=_required(args, "split_manifest", "--split-manifest"),
                feature_cache_manifest_path=_required(
                    args, "feature_cache_manifest", "--feature-cache-manifest"
                ),
                config_path=_required(args, "config", "--config"),
                independent_audit_path=_required(
                    args, "independent_audit", "--independent-audit"
                ),
                source_roots=roots,
                output_path=args.output,
                lifecycle_root=args.lifecycle_root,
                test_access_ledger_path=args.test_access_ledger,
                candidate_reason_zh=_required(
                    args, "candidate_reason_zh", "--candidate-reason-zh"
                ),
                validation_metrics=metrics,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    except (ModelLifecycleError, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"模型候选冻结门禁失败：{exc}") from exc


if __name__ == "__main__":
    main()
