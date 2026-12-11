#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bioisostere_pipeline.modeling.data import build_model_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="流式构建蛋白序列—分子对联合建模母表")
    parser.add_argument("--config", default="configs/application/modeling.json")
    parser.add_argument("--input", default="data/processed/target_pairs.parquet")
    parser.add_argument("--chembl-db", default="data/raw/chembl_37/chembl_37.db")
    parser.add_argument(
        "--output", default="data/processed/application/modeling/protein_pair_dataset.parquet"
    )
    parser.add_argument("--batch-rows", type=int)
    parser.add_argument("--scaffold-workers", type=int, default=0)
    parser.add_argument("--sequence-mapping", type=Path)
    parser.add_argument("--sequence-quarantine", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = config["paths"]
    data = config["data"]
    threshold = float(config["task"]["classification"]["conserving_abs_delta"])
    manifest = build_model_dataset(
        args.input,
        args.chembl_db,
        args.output,
        sequence_mapping_path=args.sequence_mapping or paths["sequence_mapping"],
        sequence_quarantine_path=args.sequence_quarantine or paths["sequence_quarantine"],
        batch_rows=args.batch_rows or int(data["streaming_batch_rows"]),
        allowed_amino_acids=data["allowed_amino_acids"],
        max_unknown_residue_fraction=float(data["max_unknown_residue_fraction"]),
        classification_threshold=threshold,
        scaffold_workers=args.scaffold_workers,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
