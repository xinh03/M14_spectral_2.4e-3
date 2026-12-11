#!/usr/bin/env python3
"""Compare serial and scaffold-parallel model-dataset construction on a prefix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq

from bioisostere_pipeline.modeling.data import build_model_dataset, sha256_file


def write_prefix(source: Path, destination: Path, rows: int, batch_rows: int) -> int:
    parquet = pq.ParquetFile(source)
    writer = pq.ParquetWriter(
        destination, parquet.schema_arrow, compression="zstd", use_dictionary=True
    )
    written = 0
    try:
        for batch in parquet.iter_batches(batch_size=batch_rows):
            remaining = rows - written
            if remaining <= 0:
                break
            selected = batch if batch.num_rows <= remaining else batch.slice(0, remaining)
            writer.write_batch(selected)
            written += selected.num_rows
    finally:
        writer.close()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--chembl-db", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--batch-rows", type=int, default=65_536)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    subset = args.output_dir / "input.parquet"
    written = write_prefix(args.input, subset, args.rows, args.batch_rows)

    results = {}
    for name, workers in (("serial", 0), ("parallel", args.workers)):
        root = args.output_dir / name
        root.mkdir()
        output = root / "protein_pair_dataset.parquet"
        started = time.perf_counter()
        manifest = build_model_dataset(
            subset,
            args.chembl_db,
            output,
            sequence_mapping_path=root / "target_sequences.parquet",
            sequence_quarantine_path=root / "target_sequence_quarantine.parquet",
            batch_rows=args.batch_rows,
            scaffold_workers=workers,
        )
        results[name] = {
            "seconds": time.perf_counter() - started,
            "rows": manifest["output_rows"],
            "sha256": sha256_file(output),
            "schema": str(pq.ParquetFile(output).schema_arrow),
            "scaffold_workers": workers,
            "precomputed_scaffold_count": manifest["precomputed_scaffold_count"],
        }
    if results["serial"]["rows"] != results["parallel"]["rows"]:
        raise RuntimeError("serial and parallel row counts differ")
    if results["serial"]["schema"] != results["parallel"]["schema"]:
        raise RuntimeError("serial and parallel schemas differ")
    if results["serial"]["sha256"] != results["parallel"]["sha256"]:
        raise RuntimeError("serial and parallel Parquet payloads differ")
    payload = {
        "input_rows": written,
        "results": results,
        "speedup": results["serial"]["seconds"] / results["parallel"]["seconds"],
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
