#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bioisostere_pipeline.modeling.splits import SPLIT_REQUIREMENTS, build_split_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建八种严格冷启动 split manifests")
    parser.add_argument("--config", default="configs/application/modeling.json")
    parser.add_argument(
        "--dataset", default="data/processed/application/modeling/protein_pair_dataset.parquet"
    )
    parser.add_argument("--output-root")
    parser.add_argument("--external-sequence-clusters")
    parser.add_argument("--external-sequence-cluster-tool")
    parser.add_argument("--external-sequence-cluster-command")
    parser.add_argument("--external-sequence-cluster-identity-definition")
    parser.add_argument("--external-sequence-cluster-coverage-threshold", type=float)
    parser.add_argument("--batch-rows", type=int)
    parser.add_argument(
        "--split",
        action="append",
        choices=tuple(SPLIT_REQUIREMENTS),
        help="仅构建指定 split；可重复传入。缺省时构建全部八种。大型任务建议逐种运行。",
    )
    parser.add_argument("--mapping-batch-rows", type=int, default=65_536)
    parser.add_argument(
        "--allow-ratio-drift",
        action="store_true",
        help="仅停止抛异常以便审计；产物标记 diagnostic_only，禁止用于训练或调参",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    split = config["splits"]
    output_root = args.output_root or config["paths"]["split_root"]
    external_metadata = {
        key: value
        for key, value in {
            "tool": args.external_sequence_cluster_tool,
            "command": args.external_sequence_cluster_command,
            "identity_definition": args.external_sequence_cluster_identity_definition,
            "coverage_threshold": args.external_sequence_cluster_coverage_threshold,
        }.items()
        if value is not None
    }
    index = build_split_manifests(
        args.dataset,
        output_root,
        seed=int(split["seed"]),
        ratios=split["ratios"],
        ratio_tolerance=float(split["ratio_tolerance"]),
        fail_on_ratio_drift=bool(split["fail_on_giant_component"])
        and not args.allow_ratio_drift,
        batch_rows=args.batch_rows or int(config["data"]["streaming_batch_rows"]),
        external_sequence_cluster_path=args.external_sequence_clusters,
        external_sequence_cluster_metadata=external_metadata,
        sequence_similarity_threshold=float(
            split["sequence_clustering"]["primary_identity_threshold"]
        ),
        split_ids=args.split,
        mapping_batch_rows=args.mapping_batch_rows,
    )
    print(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
