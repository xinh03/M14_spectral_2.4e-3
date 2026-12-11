#!/usr/bin/env python3
"""签发、消费或核验严格的一次性 test 访问授权。"""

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
    authorize_test_evaluation,
    complete_test_evaluation,
    fail_test_evaluation,
    verify_test_lifecycle,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="管理冻结候选的一次性 test 访问状态机")
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, help="一次性授权文件")
    parser.add_argument(
        "--action",
        choices=("authorize", "complete", "failed"),
        default="authorize",
        help="状态变更；默认为签发授权",
    )
    parser.add_argument("--result", type=Path, help="complete 时必需的测试结果文件")
    parser.add_argument("--error-zh", help="failed 时必需的中文错误说明")
    parser.add_argument("--verify-only", action="store_true", help="只读验证，不改变状态")
    return parser


def _require(value, flag: str):
    if value is None:
        raise ModelLifecycleError(f"当前操作必须提供 {flag}")
    return value


def main() -> None:
    args = _parser().parse_args()
    try:
        if args.verify_only:
            result = verify_test_lifecycle(
                frozen_manifest_path=args.frozen_manifest,
                authorization_path=args.authorization,
            )
        elif args.action == "authorize":
            result = authorize_test_evaluation(
                frozen_manifest_path=args.frozen_manifest,
                authorization_path=_require(args.authorization, "--authorization"),
            )
        elif args.action == "complete":
            result = complete_test_evaluation(
                frozen_manifest_path=args.frozen_manifest,
                authorization_path=_require(args.authorization, "--authorization"),
                result_path=_require(args.result, "--result"),
            )
        else:
            result = fail_test_evaluation(
                frozen_manifest_path=args.frozen_manifest,
                authorization_path=_require(args.authorization, "--authorization"),
                error_zh=_require(args.error_zh, "--error-zh"),
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    except (ModelLifecycleError, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"一次性 test 访问门禁失败：{exc}") from exc


if __name__ == "__main__":
    main()
