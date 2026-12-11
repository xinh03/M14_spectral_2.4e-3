#!/usr/bin/env python3
"""Audit AlphaFold and experimental PDB coverage for M15 cold targets."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from bioisostere_pipeline.modeling.data import sha256_file


ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"
PDBE_API = "https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{accession}"
PDBE_LIGAND_SITES_API = "https://www.ebi.ac.uk/pdbe/api/uniprot/ligand_sites/{accession}"
PDBE_LIGANDS_API = "https://www.ebi.ac.uk/pdbe/api/uniprot/ligands/{accession}"


def fetch_json(url: str, *, attempts: int = 3) -> tuple[int, Any | None, str | None]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CAODH-bioisostere-M15-coverage-audit/1.0"},
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.load(response), None
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return 404, None, None
            error = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            error = str(exc)
        except Exception as exc:  # remote connection resets vary by Python/OpenSSL version
            error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(1.0 + attempt)
    return 0, None, error


def query_accession(accession: str) -> dict[str, Any]:
    af_url = ALPHAFOLD_API.format(accession=accession)
    af_status, af_payload, af_error = fetch_json(af_url)
    af_record = af_payload[0] if isinstance(af_payload, list) and af_payload else None
    pdbe_url = PDBE_API.format(accession=accession)
    pdbe_status, pdbe_payload, pdbe_error = fetch_json(pdbe_url)
    structures = []
    if isinstance(pdbe_payload, dict):
        structures = pdbe_payload.get(accession, [])
        if not structures and len(pdbe_payload) == 1:
            structures = next(iter(pdbe_payload.values()))
    pdb_ids = sorted({str(row["pdb_id"]) for row in structures if row.get("pdb_id")})
    coverages = [float(row["coverage"]) for row in structures if row.get("coverage") is not None]
    resolutions = [
        float(row["resolution"])
        for row in structures
        if row.get("resolution") is not None
    ]
    ligand_sites_url = PDBE_LIGAND_SITES_API.format(accession=accession)
    ligand_sites_status, ligand_sites_payload, ligand_sites_error = fetch_json(
        ligand_sites_url
    )
    ligand_site_record = None
    if isinstance(ligand_sites_payload, dict):
        ligand_site_record = ligand_sites_payload.get(accession)
        if ligand_site_record is None and len(ligand_sites_payload) == 1:
            ligand_site_record = next(iter(ligand_sites_payload.values()))
    site_groups = (
        ligand_site_record.get("data", [])
        if isinstance(ligand_site_record, dict)
        else []
    )
    ligand_site_residues: set[int] = set()
    ligand_site_names: set[str] = set()
    ligand_site_pdb_ids: set[str] = set()
    for group in site_groups:
        if group.get("name"):
            ligand_site_names.add(str(group["name"]))
        for residue in group.get("residues", []):
            start = residue.get("startIndex")
            end = residue.get("endIndex", start)
            if start is not None and end is not None:
                ligand_site_residues.update(range(int(start), int(end) + 1))
            ligand_site_pdb_ids.update(map(str, residue.get("allPDBEntries", [])))

    ligands_url = PDBE_LIGANDS_API.format(accession=accession)
    ligands_status, ligands_payload, ligands_error = fetch_json(ligands_url)
    ligand_rows = []
    if isinstance(ligands_payload, dict):
        ligand_rows = ligands_payload.get(accession, [])
        if not ligand_rows and len(ligands_payload) == 1:
            ligand_rows = next(iter(ligands_payload.values()))
    direct_ligand_codes: set[str] = set()
    scaffold_ligand_codes: set[str] = set()
    for item in ligand_rows if isinstance(ligand_rows, list) else []:
        if not isinstance(item, dict):
            continue
        for code, details in item.items():
            if not isinstance(details, dict) or not details.get("directly_interacts"):
                continue
            direct_ligand_codes.add(str(code))
            scaffold = details.get("scaffold_id")
            if isinstance(scaffold, str) and len(scaffold) >= 6:
                scaffold_ligand_codes.add(str(code))
    confident_fraction = None
    if af_record is not None:
        confident_fraction = float(af_record.get("fractionPlddtConfident", 0.0)) + float(
            af_record.get("fractionPlddtVeryHigh", 0.0)
        )
    return {
        "protein_accession": accession,
        "alphafold_url": af_url,
        "alphafold_http_status": af_status,
        "alphafold_error": af_error,
        "alphafold_available": af_record is not None,
        "alphafold_model_id": af_record.get("modelEntityId") if af_record else None,
        "alphafold_version": af_record.get("latestVersion") if af_record else None,
        "alphafold_global_plddt": (
            float(af_record["globalMetricValue"])
            if af_record and af_record.get("globalMetricValue") is not None
            else None
        ),
        "alphafold_confident_fraction": confident_fraction,
        "alphafold_cif_url": af_record.get("cifUrl") if af_record else None,
        "alphafold_pae_url": af_record.get("paeDocUrl") if af_record else None,
        "pdbe_url": pdbe_url,
        "pdbe_http_status": pdbe_status,
        "pdbe_error": pdbe_error,
        "experimental_pdb_available": bool(pdb_ids),
        "experimental_pdb_count": len(pdb_ids),
        "experimental_pdb_ids": pdb_ids,
        "experimental_max_sequence_coverage": max(coverages) if coverages else None,
        "experimental_best_resolution": min(resolutions) if resolutions else None,
        "ligand_sites_url": ligand_sites_url,
        "ligand_sites_http_status": ligand_sites_status,
        "ligand_sites_error": ligand_sites_error,
        "ligand_site_group_count": len(site_groups),
        "ligand_site_residue_count": len(ligand_site_residues),
        "ligand_site_residue_indices": sorted(ligand_site_residues),
        "ligand_site_names": sorted(ligand_site_names),
        "ligand_site_pdb_ids": sorted(ligand_site_pdb_ids),
        "ligands_url": ligands_url,
        "ligands_http_status": ligands_status,
        "ligands_error": ligands_error,
        "direct_ligand_count": len(direct_ligand_codes),
        "direct_ligand_codes": sorted(direct_ligand_codes),
        "scaffold_ligand_count": len(scaffold_ligand_codes),
        "scaffold_ligand_codes": sorted(scaffold_ligand_codes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    target_rows = pq.read_table(
        args.targets,
        columns=[
            "target_chembl_id",
            "protein_accession",
            "sequence_sha256",
            "sequence_length",
            "sequence_db_source",
            "sequence_organism",
            "target_sequence_mapping_status",
        ],
    ).to_pylist()
    validation_rows = pq.read_table(
        args.validation,
        columns=["target_chembl_id", "sequence_sha256", "sequence_cluster"],
    ).to_pylist()
    validation_keys = sorted(
        {
            (str(row["target_chembl_id"]), str(row["sequence_sha256"]), str(row["sequence_cluster"]))
            for row in validation_rows
        }
    )
    lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in target_rows:
        key = (str(row["target_chembl_id"]), str(row["sequence_sha256"]))
        lookup.setdefault(key, []).append(row)

    mapped = []
    missing_mapping = []
    for target, sequence, cluster in validation_keys:
        candidates = lookup.get((target, sequence), [])
        candidates = sorted(
            candidates,
            key=lambda row: (
                str(row.get("sequence_db_source")) != "SWISS-PROT",
                str(row.get("protein_accession")),
            ),
        )
        if not candidates or not candidates[0].get("protein_accession"):
            missing_mapping.append({"target_chembl_id": target, "sequence_sha256": sequence})
            continue
        selected = candidates[0]
        mapped.append(
            {
                "target_chembl_id": target,
                "sequence_sha256": sequence,
                "sequence_cluster": cluster,
                "protein_accession": str(selected["protein_accession"]),
                "sequence_length": int(selected["sequence_length"]),
                "sequence_db_source": str(selected["sequence_db_source"]),
                "sequence_organism": str(selected["sequence_organism"]),
                "target_sequence_mapping_status": str(
                    selected["target_sequence_mapping_status"]
                ),
                "accession_candidates": len(candidates),
            }
        )

    accessions = sorted({row["protein_accession"] for row in mapped})
    queried = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(query_accession, accession): accession for accession in accessions
        }
        for future in as_completed(futures):
            accession = futures[future]
            queried[accession] = future.result()
    rows = [{**row, **queried[row["protein_accession"]]} for row in mapped]
    af_available = [row for row in rows if row["alphafold_available"]]
    af_confident = [
        row
        for row in af_available
        if row["alphafold_global_plddt"] is not None
        and row["alphafold_global_plddt"] >= 70.0
        and row["alphafold_confident_fraction"] is not None
        and row["alphafold_confident_fraction"] >= 0.70
    ]
    pdb_available = [row for row in rows if row["experimental_pdb_available"]]
    ligand_site_available = [row for row in rows if row["ligand_site_residue_count"] >= 3]
    scaffold_ligand_available = [row for row in rows if row["scaffold_ligand_count"] > 0]
    pocket_lite_ready = [
        row
        for row in rows
        if row["alphafold_available"]
        and row["ligand_site_residue_count"] >= 3
        and row["scaffold_ligand_count"] > 0
    ]
    errors = [
        row
        for row in rows
        if row["alphafold_error"] is not None
        or row["pdbe_error"] is not None
        or row["ligand_sites_error"] is not None
        or row["ligands_error"] is not None
    ]
    summary = {
        "schema_version": "m15-pocket-structure-coverage-v1",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": "train-only-derived_inner_sequence_cluster_validation_targets",
        "development_only": True,
        "coordinate_files_downloaded": False,
        "targets_input": {
            "path": str(args.targets.resolve()),
            "sha256": sha256_file(args.targets),
        },
        "validation_input": {
            "path": str(args.validation.resolve()),
            "sha256": sha256_file(args.validation),
        },
        "validation_targets": len(validation_keys),
        "mapped_accessions": len(mapped),
        "unique_accessions": len(accessions),
        "missing_accession_mapping": len(missing_mapping),
        "alphafold_available": len(af_available),
        "alphafold_available_fraction": len(af_available) / len(rows) if rows else 0.0,
        "alphafold_high_confidence_heuristic": len(af_confident),
        "alphafold_high_confidence_fraction": len(af_confident) / len(rows) if rows else 0.0,
        "experimental_pdb_available": len(pdb_available),
        "experimental_pdb_available_fraction": len(pdb_available) / len(rows) if rows else 0.0,
        "ligand_site_residue_mapping_available": len(ligand_site_available),
        "ligand_site_residue_mapping_fraction": (
            len(ligand_site_available) / len(rows) if rows else 0.0
        ),
        "direct_scaffold_ligand_available": len(scaffold_ligand_available),
        "direct_scaffold_ligand_fraction": (
            len(scaffold_ligand_available) / len(rows) if rows else 0.0
        ),
        "pocket_lite_ready": len(pocket_lite_ready),
        "pocket_lite_ready_fraction": len(pocket_lite_ready) / len(rows) if rows else 0.0,
        "request_errors": len(errors),
        "alphafold_api_template": ALPHAFOLD_API,
        "pdbe_api_template": PDBE_API,
        "pdbe_ligand_sites_api_template": PDBE_LIGAND_SITES_API,
        "pdbe_ligands_api_template": PDBE_LIGANDS_API,
        "high_confidence_heuristic": "global_pLDDT>=70 and confident+very_high residue fraction>=0.70",
        "warning": "Ligand-site coverage is observational PDB coverage and may not match the assayed ligand or protein state.",
    }
    args.output.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "per_target.parquet", compression="zstd")
    (args.output / "summary.json").write_text(
        json.dumps({**summary, "missing_mapping": missing_mapping}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
