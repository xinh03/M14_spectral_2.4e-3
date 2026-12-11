#!/usr/bin/env python3
"""从旧 train 的序列簇构建 M7 80/10/10 inner split。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.m7_splits import build_m7_inner_split


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 M7 inner sequence-cluster split")
    parser.add_argument(
        "--old-assignments", type=Path,
        default=Path("data/processed/application/splits/sequence_cluster_holdout/group_assignments.parquet"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/processed/application/m7/splits/inner_sequence_cluster"),
    )
    args = parser.parse_args()
    result = build_m7_inner_split(args.old_assignments, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
