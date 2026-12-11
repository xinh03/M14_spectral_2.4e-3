#!/usr/bin/env python3
"""构建 M7 old-train-only Ki/Kd 高质量证据单元。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.m7_data import build_m7_quality_dataset, export_activity_provenance


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 M7 高质量数据集")
    parser.add_argument("--mother", type=Path, default=Path("data/processed/application/modeling/protein_pair_dataset.parquet"))
    parser.add_argument("--sequence-clusters", type=Path, default=Path("data/processed/application/splits/sequence_clusters.parquet"))
    parser.add_argument("--inner-assignments", type=Path, default=Path("data/processed/application/m7/splits/inner_sequence_cluster/group_assignments.parquet"))
    parser.add_argument("--workspace", type=Path, default=Path("data/interim/bioisostere_workspace.sqlite"))
    parser.add_argument("--incident", type=Path, default=Path("docs/test_access_incident_20260801.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/application/m7/quality_dataset"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--memory-limit", default="64GB")
    args = parser.parse_args()
    provenance = args.output / "activity_provenance.parquet"
    provenance_result = export_activity_provenance(args.workspace, provenance)
    result = build_m7_quality_dataset(
        mother_parquet=args.mother,
        sequence_clusters=args.sequence_clusters,
        inner_assignments=args.inner_assignments,
        provenance_parquet=provenance,
        incident_json=args.incident,
        output_directory=args.output,
        threads=args.threads,
        memory_limit=args.memory_limit,
    )
    result["provenance_export"] = provenance_result
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
