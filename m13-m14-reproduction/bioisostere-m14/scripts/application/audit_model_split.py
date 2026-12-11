#!/usr/bin/env python3
"""对冻结数据、split mapping 与可选特征缓存执行独立只读审计。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bioisostere_pipeline.modeling.audit import (  # noqa: E402
    audit_model_split,
    write_audit_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="独立重算模型 split/leakage/cache 合同")
    parser.add_argument("--dataset", type=Path, required=True, help="冻结建模 Parquet")
    parser.add_argument("--split-manifest", type=Path, required=True, help="冻结 split manifest")
    parser.add_argument("--feature-cache", type=Path, help="可选的冻结特征缓存目录")
    parser.add_argument("--batch-rows", type=int, default=65_536)
    parser.add_argument("--temporary-directory", type=Path, help="反向 pair 精确审计的临时目录")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = audit_model_split(
        args.dataset,
        args.split_manifest,
        cache_directory=args.feature_cache,
        batch_rows=args.batch_rows,
        temporary_directory=args.temporary_directory,
    )
    write_audit_outputs(report, args.output_json, args.output_report)
    print(report["summary_zh"])
    print(f"machine JSON：{args.output_json.resolve()}")
    print(f"中文报告：{args.output_report.resolve()}")
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
