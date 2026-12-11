#!/usr/bin/env python3
"""Inspect target-sequence fields available for the M15 structure coverage audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    targets = pq.read_table(args.targets)
    validation = pq.read_table(
        args.validation,
        columns=["target_chembl_id", "sequence_sha256", "sequence_cluster"],
    )
    report = {
        "target_rows": targets.num_rows,
        "target_columns": targets.column_names,
        "target_examples": targets.slice(0, 5).to_pylist(),
        "validation_rows": validation.num_rows,
        "validation_targets": len(set(validation["target_chembl_id"].to_pylist())),
        "validation_sequences": len(set(validation["sequence_sha256"].to_pylist())),
        "validation_clusters": len(set(validation["sequence_cluster"].to_pylist())),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
