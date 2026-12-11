#!/usr/bin/env python3
"""Build train/development pocket-residue mappings from PDBe ligand annotations."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from audit_m15_pocket_structure_coverage import (
    PDBE_LIGANDS_API,
    PDBE_LIGAND_SITES_API,
    fetch_json,
)
from bioisostere_pipeline.modeling.data import sha256_file


def query_pocket(accession: str) -> dict[str, Any]:
    sites_status, sites_payload, sites_error = fetch_json(
        PDBE_LIGAND_SITES_API.format(accession=accession)
    )
    ligands_status, ligands_payload, ligands_error = fetch_json(
        PDBE_LIGANDS_API.format(accession=accession)
    )
    site_record = sites_payload.get(accession) if isinstance(sites_payload, dict) else None
    if site_record is None and isinstance(sites_payload, dict) and len(sites_payload) == 1:
        site_record = next(iter(sites_payload.values()))
    ligand_rows = ligands_payload.get(accession, []) if isinstance(ligands_payload, dict) else []
    if not ligand_rows and isinstance(ligands_payload, dict) and len(ligands_payload) == 1:
        ligand_rows = next(iter(ligands_payload.values()))

    scaffold_codes = set()
    for item in ligand_rows if isinstance(ligand_rows, list) else []:
        if not isinstance(item, dict):
            continue
        for code, details in item.items():
            if not isinstance(details, dict) or not details.get("directly_interacts"):
                continue
            scaffold = details.get("scaffold_id")
            if isinstance(scaffold, str) and len(scaffold) >= 6:
                scaffold_codes.add(str(code))

    residues: set[int] = set()
    used_codes: set[str] = set()
    pdb_ids: set[str] = set()
    groups = site_record.get("data", []) if isinstance(site_record, dict) else []
    for group in groups:
        code = str(group.get("accession", ""))
        if code not in scaffold_codes:
            continue
        used_codes.add(code)
        for residue in group.get("residues", []):
            start = residue.get("startIndex")
            end = residue.get("endIndex", start)
            if start is not None and end is not None:
                residues.update(range(int(start), int(end) + 1))
            pdb_ids.update(map(str, residue.get("allPDBEntries", [])))
    return {
        "protein_accession": accession,
        "pocket_residue_indices": sorted(residues),
        "pocket_ligand_codes": sorted(used_codes),
        "pocket_pdb_ids": sorted(pdb_ids),
        "pocket_available": len(residues) >= 3,
        "ligand_sites_http_status": sites_status,
        "ligands_http_status": ligands_status,
        "request_error": sites_error or ligands_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    partitions = {}
    wanted_keys = set()
    for name, path in (("train", args.train), ("validation", args.validation)):
        rows = pq.read_table(
            path, columns=["target_chembl_id", "sequence_sha256"]
        ).to_pylist()
        counts = {}
        for row in rows:
            key = (str(row["target_chembl_id"]), str(row["sequence_sha256"]))
            counts[key] = counts.get(key, 0) + 1
            wanted_keys.add(key)
        partitions[name] = counts

    target_rows = pq.read_table(
        args.targets,
        columns=[
            "target_chembl_id",
            "sequence_sha256",
            "sequence_length",
            "protein_accession",
            "sequence_db_source",
        ],
    ).to_pylist()
    candidates = {}
    for row in target_rows:
        key = (str(row["target_chembl_id"]), str(row["sequence_sha256"]))
        if key in wanted_keys and row.get("protein_accession"):
            candidates.setdefault(key, []).append(row)

    mapped = []
    missing = []
    for key in sorted(wanted_keys):
        choices = sorted(
            candidates.get(key, []),
            key=lambda row: (
                str(row.get("sequence_db_source")) != "SWISS-PROT",
                str(row.get("protein_accession")),
            ),
        )
        if not choices:
            missing.append({"target_chembl_id": key[0], "sequence_sha256": key[1]})
            continue
        row = choices[0]
        mapped.append(
            {
                "target_chembl_id": key[0],
                "sequence_sha256": key[1],
                "sequence_length": int(row["sequence_length"]),
                "protein_accession": str(row["protein_accession"]),
                "sequence_db_source": str(row["sequence_db_source"]),
            }
        )

    accessions = sorted({row["protein_accession"] for row in mapped})
    queried = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(query_pocket, accession): accession for accession in accessions
        }
        for future in as_completed(futures):
            accession = futures[future]
            try:
                queried[accession] = future.result()
            except Exception as exc:
                queried[accession] = {
                    "protein_accession": accession,
                    "pocket_residue_indices": [],
                    "pocket_ligand_codes": [],
                    "pocket_pdb_ids": [],
                    "pocket_available": False,
                    "ligand_sites_http_status": 0,
                    "ligands_http_status": 0,
                    "request_error": f"{type(exc).__name__}: {exc}",
                }
    rows = [{**row, **queried[row["protein_accession"]]} for row in mapped]
    for row in rows:
        row["pocket_residue_indices"] = [
            index
            for index in row["pocket_residue_indices"]
            if 1 <= index <= row["sequence_length"]
        ]
        row["pocket_available"] = len(row["pocket_residue_indices"]) >= 3

    availability = {
        (row["target_chembl_id"], row["sequence_sha256"]): row["pocket_available"]
        for row in rows
    }
    partition_summary = {}
    for name, counts in partitions.items():
        target_available = sum(bool(availability.get(key, False)) for key in counts)
        rows_available = sum(count for key, count in counts.items() if availability.get(key, False))
        partition_summary[name] = {
            "rows": sum(counts.values()),
            "targets": len(counts),
            "pocket_targets": target_available,
            "pocket_target_fraction": target_available / len(counts),
            "pocket_rows": rows_available,
            "pocket_row_fraction": rows_available / sum(counts.values()),
        }

    summary = {
        "schema_version": "m15-pocket-residue-mapping-v1",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "development_only": True,
        "historical_test_read": False,
        "selection": "PDBe ligand-site groups whose ligand has directly_interacts=true and a nonempty scaffold_id",
        "targets_input_sha256": sha256_file(args.targets),
        "train_input_sha256": sha256_file(args.train),
        "validation_input_sha256": sha256_file(args.validation),
        "mapped_target_sequences": len(rows),
        "unique_accessions": len(accessions),
        "missing_accession_mapping": len(missing),
        "request_errors": sum(row["request_error"] is not None for row in rows),
        "partitions": partition_summary,
        "warning": "PDB ligand sites may not match the ChEMBL assay ligand, construct, or state.",
    }
    args.output.mkdir(parents=True)
    mapping_path = args.output / "pocket_residues.parquet"
    pq.write_table(pa.Table.from_pylist(rows), mapping_path, compression="zstd")
    summary["mapping_sha256"] = sha256_file(mapping_path)
    (args.output / "manifest.json").write_text(
        json.dumps({**summary, "missing_mapping": missing}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
