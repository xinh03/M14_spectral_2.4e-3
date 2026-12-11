from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sqlite3
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


MODEL_DATASET_SCHEMA_VERSION = "1.0.0"
DEFAULT_ALLOWED_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")
_SPACE = re.compile(r"\s+")


def sha256_file(path: str | Path, *, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(*parts: object, length: int = 32) -> str:
    payload = "\x1f".join("" if part is None else str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def canonical_undirected_replacement(source_fragment: str, destination_fragment: str) -> str:
    left, right = sorted((source_fragment, destination_fragment))
    return f"{left}<=>{right}"


def make_directionless_pair_key(
    *,
    target_chembl_id: str,
    standard_type: str,
    context_smiles: str,
    source_molecule_id: str,
    destination_molecule_id: str,
    source_scaffold: str,
    destination_scaffold: str,
    undirected_replacement: str,
) -> str:
    """Hash every split-relevant, direction-invariant property of one pair."""
    molecules = sorted((source_molecule_id, destination_molecule_id))
    scaffolds = sorted((source_scaffold, destination_scaffold))
    return stable_hash(
        "evidence",
        target_chembl_id,
        standard_type,
        context_smiles,
        *molecules,
        *scaffolds,
        undirected_replacement,
        length=32,
    )


# The full release contains ~958k molecules reused across 14M pair rows.  A
# smaller cache thrashes when rows are grouped by target/assay rather than by
# molecule and turns a one-time scaffold calculation into tens of millions of
# RDKit parses.  Two million entries covers the release with headroom while
# remaining bounded for service hosts.
@lru_cache(maxsize=2_000_000)
def bemis_murcko_scaffold(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"无法解析分子并生成 scaffold：{smiles!r}")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    scaffold = MurckoScaffold.GetScaffoldForMol(molecule)
    scaffold_smiles = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=True)
    # Treating every acyclic molecule as one empty scaffold creates a giant,
    # scientifically meaningless component.  Exact canonical structures are
    # therefore the conservative identity for acyclic endpoints.
    return scaffold_smiles or f"ACYCLIC::{canonical}"


def _scaffold_record(smiles: str) -> tuple[str, str]:
    return smiles, bemis_murcko_scaffold(smiles)


def precompute_pair_scaffolds(
    input_pairs: str | Path,
    *,
    workers: int,
    batch_rows: int = 65_536,
) -> dict[str, str]:
    """Precompute every unique endpoint scaffold once, optionally in parallel."""
    if workers < 1:
        raise ValueError("scaffold workers must be positive")
    parquet = pq.ParquetFile(input_pairs)
    required = {"source_smiles", "destination_smiles"}
    if not required.issubset(parquet.schema_arrow.names):
        raise ValueError(f"input pairs missing scaffold columns: {sorted(required)}")
    unique: set[str] = set()
    for batch in parquet.iter_batches(
        batch_size=batch_rows,
        columns=["source_smiles", "destination_smiles"],
    ):
        for column in batch.columns:
            unique.update(str(value) for value in column.to_pylist() if value is not None)
    ordered = sorted(unique)
    if workers == 1:
        return dict(map(_scaffold_record, ordered))
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        return dict(executor.map(_scaffold_record, ordered, chunksize=256))


@dataclass(frozen=True)
class SequenceRecord:
    target_id: int
    target_chembl_id: str
    target_type: str
    accession: str
    sequence: str
    sequence_sha256: str
    sequence_md5sum: str
    sequence_length: int
    db_source: str
    db_version: str
    organism: str | None
    mapping_status: str = "mapped_single_sequence"

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "target_chembl_id": self.target_chembl_id,
            "target_type": self.target_type,
            "protein_accession": self.accession,
            "protein_sequence": self.sequence,
            "sequence_sha256": self.sequence_sha256,
            "sequence_md5sum": self.sequence_md5sum,
            "sequence_length": self.sequence_length,
            "sequence_db_source": self.db_source,
            "sequence_db_version": self.db_version,
            "sequence_organism": self.organism,
            "target_sequence_mapping_status": self.mapping_status,
        }


def _normalize_sequence(value: str | None) -> str:
    return _SPACE.sub("", value or "").upper()


def _mapping_quarantine_row(
    target_id: int,
    chembl_id: str,
    target_type: str,
    reason: str,
    detail: str,
) -> dict[str, Any]:
    return {
        "target_id": target_id,
        "target_chembl_id": chembl_id,
        "target_type": target_type,
        "mapping_status": reason,
        "detail": detail,
    }


def load_single_protein_sequences(
    chembl_database: str | Path,
    *,
    allowed_amino_acids: Iterable[str] = DEFAULT_ALLOWED_AMINO_ACIDS,
    max_unknown_residue_fraction: float = 0.01,
) -> tuple[dict[str, SequenceRecord], list[dict[str, Any]]]:
    """Load an auditable one-sequence mapping for ChEMBL SINGLE PROTEIN targets.

    Ambiguous and invalid targets are quarantined rather than resolved with an
    arbitrary first row.  Identical component rows are collapsed only when the
    normalized sequence is identical.
    """
    allowed = frozenset(allowed_amino_acids)
    connection = sqlite3.connect(f"file:{Path(chembl_database).resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """
        SELECT td.tid AS target_id,
               td.chembl_id AS target_chembl_id,
               td.target_type,
               td.organism AS target_organism,
               tc.component_id,
               tc.homologue,
               cs.component_type,
               cs.accession,
               cs.sequence,
               cs.sequence_md5sum,
               cs.organism AS sequence_organism,
               cs.db_source,
               cs.db_version
        FROM target_dictionary AS td
        LEFT JOIN target_components AS tc
          ON tc.tid = td.tid AND tc.homologue = 0
        LEFT JOIN component_sequences AS cs
          ON cs.component_id = tc.component_id
        WHERE td.target_type = 'SINGLE PROTEIN'
        ORDER BY td.chembl_id, cs.accession, tc.component_id
        """
    ).fetchall()
    connection.close()

    grouped: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        grouped[str(row["target_chembl_id"])].append(row)

    mapped: dict[str, SequenceRecord] = {}
    quarantine: list[dict[str, Any]] = []
    for chembl_id, candidates in grouped.items():
        first = candidates[0]
        target_id = int(first["target_id"])
        target_type = str(first["target_type"])
        protein_candidates = [
            row
            for row in candidates
            if row["component_id"] is not None
            and row["component_type"] == "PROTEIN"
            and _normalize_sequence(row["sequence"])
        ]
        if not protein_candidates:
            quarantine.append(
                _mapping_quarantine_row(
                    target_id, chembl_id, target_type, "missing_protein_sequence", "无非同源蛋白序列"
                )
            )
            continue
        by_sequence: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in protein_candidates:
            by_sequence[_normalize_sequence(row["sequence"])].append(row)
        if len(by_sequence) != 1:
            quarantine.append(
                _mapping_quarantine_row(
                    target_id,
                    chembl_id,
                    target_type,
                    "ambiguous_multiple_sequences",
                    f"发现 {len(by_sequence)} 条不同的规范序列",
                )
            )
            continue
        sequence, sequence_rows = next(iter(by_sequence.items()))
        illegal = sorted(set(sequence) - allowed)
        unknown_count = sum(residue not in set("ACDEFGHIKLMNPQRSTVWY") for residue in sequence)
        unknown_fraction = unknown_count / len(sequence)
        if illegal:
            quarantine.append(
                _mapping_quarantine_row(
                    target_id, chembl_id, target_type, "illegal_residue", "非法残基：" + "".join(illegal)
                )
            )
            continue
        if unknown_fraction > max_unknown_residue_fraction:
            quarantine.append(
                _mapping_quarantine_row(
                    target_id,
                    chembl_id,
                    target_type,
                    "too_many_unknown_residues",
                    f"未知/非标准残基比例 {unknown_fraction:.6f}",
                )
            )
            continue
        chosen = sorted(
            sequence_rows,
            key=lambda row: (str(row["accession"] or ""), int(row["component_id"])),
        )[0]
        accession_values = sorted({str(row["accession"] or "") for row in sequence_rows})
        mapped[chembl_id] = SequenceRecord(
            target_id=target_id,
            target_chembl_id=chembl_id,
            target_type=target_type,
            accession=";".join(accession_values),
            sequence=sequence,
            sequence_sha256=hashlib.sha256(sequence.encode("ascii")).hexdigest(),
            sequence_md5sum=hashlib.md5(sequence.encode("ascii"), usedforsecurity=False).hexdigest(),
            sequence_length=len(sequence),
            db_source=str(chosen["db_source"] or ""),
            db_version=str(chosen["db_version"] or ""),
            organism=chosen["sequence_organism"] or first["target_organism"],
        )
    return mapped, quarantine


APPENDED_FIELDS = pa.schema(
    [
        ("model_row_id", pa.string()),
        ("directionless_pair_key", pa.string()),
        ("undirected_compound_pair_key", pa.string()),
        ("source_scaffold", pa.string()),
        ("destination_scaffold", pa.string()),
        ("undirected_scaffold_pair", pa.string()),
        ("undirected_replacement", pa.string()),
        ("protein_accession", pa.string()),
        ("protein_sequence", pa.string()),
        ("sequence_sha256", pa.string()),
        ("sequence_md5sum", pa.string()),
        ("sequence_length", pa.int64()),
        ("sequence_db_source", pa.string()),
        ("sequence_db_version", pa.string()),
        ("sequence_organism", pa.string()),
        ("target_sequence_mapping_status", pa.string()),
        ("model_activity_class", pa.string()),
    ]
)


def _activity_class(delta: float, threshold: float) -> str:
    if delta < -threshold:
        return "decreased"
    if delta > threshold:
        return "increased"
    return "conserved"


def _append_model_columns(
    batch: pa.RecordBatch,
    sequences: dict[str, SequenceRecord],
    classification_threshold: float,
    scaffold_lookup: dict[str, str] | None = None,
) -> tuple[pa.RecordBatch | None, int]:
    values = batch.to_pydict()
    required = {
        "target_chembl_id",
        "target_type",
        "standard_type",
        "context_smiles",
        "source_molecule_id",
        "destination_molecule_id",
        "source_smiles",
        "destination_smiles",
        "source_fragment",
        "destination_fragment",
        "source_pactivity",
        "destination_pactivity",
        "delta_pactivity",
    }
    missing = required - set(values)
    if missing:
        raise ValueError(f"建模母表缺少字段：{sorted(missing)}")
    keep_indices: list[int] = []
    appended: dict[str, list[Any]] = {field.name: [] for field in APPENDED_FIELDS}
    rejected = 0
    for index in range(batch.num_rows):
        chembl_id = values["target_chembl_id"][index]
        if values["target_type"][index] != "SINGLE PROTEIN" or chembl_id not in sequences:
            rejected += 1
            continue
        sequence = sequences[str(chembl_id)]
        source_activity = float(values["source_pactivity"][index])
        destination_activity = float(values["destination_pactivity"][index])
        delta_activity = float(values["delta_pactivity"][index])
        if not all(math.isfinite(value) for value in (source_activity, destination_activity, delta_activity)):
            raise ValueError("活性标签含 NaN/Inf，拒绝进入建模母表")
        if not math.isclose(
            destination_activity - source_activity,
            delta_activity,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise ValueError("delta_pactivity 与 destination-source 不一致")
        source_molecule = str(values["source_molecule_id"][index])
        destination_molecule = str(values["destination_molecule_id"][index])
        source_smiles = str(values["source_smiles"][index])
        destination_smiles = str(values["destination_smiles"][index])
        source_scaffold = (
            scaffold_lookup[source_smiles]
            if scaffold_lookup is not None
            else bemis_murcko_scaffold(source_smiles)
        )
        destination_scaffold = (
            scaffold_lookup[destination_smiles]
            if scaffold_lookup is not None
            else bemis_murcko_scaffold(destination_smiles)
        )
        source_fragment = str(values["source_fragment"][index])
        destination_fragment = str(values["destination_fragment"][index])
        context = str(values["context_smiles"][index])
        standard_type = str(values["standard_type"][index])
        molecule_pair = tuple(sorted((source_molecule, destination_molecule)))
        scaffold_pair = tuple(sorted((source_scaffold, destination_scaffold)))
        undirected_compound_key = stable_hash("compound", *molecule_pair, length=24)
        undirected_replacement = canonical_undirected_replacement(
            source_fragment, destination_fragment
        )
        directionless_pair_key = make_directionless_pair_key(
            target_chembl_id=str(chembl_id),
            standard_type=standard_type,
            context_smiles=context,
            source_molecule_id=source_molecule,
            destination_molecule_id=destination_molecule,
            source_scaffold=source_scaffold,
            destination_scaffold=destination_scaffold,
            undirected_replacement=undirected_replacement,
        )
        original_pair_id = values.get("pair_id", [None] * batch.num_rows)[index]
        model_row_id = stable_hash(
            "row",
            directionless_pair_key,
            original_pair_id,
            source_molecule,
            destination_molecule,
            source_fragment,
            destination_fragment,
            length=32,
        )
        keep_indices.append(index)
        appended["model_row_id"].append(model_row_id)
        appended["directionless_pair_key"].append(directionless_pair_key)
        appended["undirected_compound_pair_key"].append(undirected_compound_key)
        appended["source_scaffold"].append(source_scaffold)
        appended["destination_scaffold"].append(destination_scaffold)
        appended["undirected_scaffold_pair"].append(
            stable_hash("scaffold", *scaffold_pair, length=24)
        )
        appended["undirected_replacement"].append(undirected_replacement)
        appended["protein_accession"].append(sequence.accession)
        appended["protein_sequence"].append(sequence.sequence)
        appended["sequence_sha256"].append(sequence.sequence_sha256)
        appended["sequence_md5sum"].append(sequence.sequence_md5sum)
        appended["sequence_length"].append(sequence.sequence_length)
        appended["sequence_db_source"].append(sequence.db_source)
        appended["sequence_db_version"].append(sequence.db_version)
        appended["sequence_organism"].append(sequence.organism)
        appended["target_sequence_mapping_status"].append(sequence.mapping_status)
        appended["model_activity_class"].append(
            _activity_class(delta_activity, classification_threshold)
        )
    if not keep_indices:
        return None, rejected
    filtered = batch.take(pa.array(keep_indices, type=pa.int64()))
    table = pa.Table.from_batches([filtered])
    for field in APPENDED_FIELDS:
        table = table.append_column(field, pa.array(appended[field.name], type=field.type))
    return table.to_batches()[0], rejected


def _write_pylist(path: Path, rows: list[dict[str, Any]], schema: pa.Schema | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, compression="zstd", use_dictionary=True)


def build_model_dataset(
    input_pairs: str | Path,
    chembl_database: str | Path,
    output_path: str | Path,
    *,
    sequence_mapping_path: str | Path | None = None,
    sequence_quarantine_path: str | Path | None = None,
    batch_rows: int = 65_536,
    allowed_amino_acids: Iterable[str] = DEFAULT_ALLOWED_AMINO_ACIDS,
    max_unknown_residue_fraction: float = 0.01,
    classification_threshold: float = 1.0,
    scaffold_workers: int = 0,
) -> dict[str, Any]:
    """Stream target-pair Parquet into the sequence-joint modelling dataset."""
    input_pairs = Path(input_pairs)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sequence_mapping_path = Path(sequence_mapping_path or output_path.with_name("target_sequences.parquet"))
    sequence_quarantine_path = Path(
        sequence_quarantine_path or output_path.with_name("target_sequence_quarantine.parquet")
    )
    sequences, quarantine = load_single_protein_sequences(
        chembl_database,
        allowed_amino_acids=allowed_amino_acids,
        max_unknown_residue_fraction=max_unknown_residue_fraction,
    )
    _write_pylist(sequence_mapping_path, [record.as_dict() for record in sequences.values()])
    quarantine_schema = pa.schema(
        [
            ("target_id", pa.int64()),
            ("target_chembl_id", pa.string()),
            ("target_type", pa.string()),
            ("mapping_status", pa.string()),
            ("detail", pa.string()),
        ]
    )
    _write_pylist(sequence_quarantine_path, quarantine, schema=quarantine_schema)

    scaffold_lookup = (
        precompute_pair_scaffolds(
            input_pairs, workers=scaffold_workers, batch_rows=batch_rows
        )
        if scaffold_workers > 0
        else None
    )
    parquet = pq.ParquetFile(input_pairs)
    existing = set(parquet.schema_arrow.names)
    collisions = existing & set(APPENDED_FIELDS.names)
    if collisions:
        raise ValueError(f"输入已含建模派生字段，拒绝覆盖：{sorted(collisions)}")
    output_schema = pa.schema(list(parquet.schema_arrow) + list(APPENDED_FIELDS))
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    writer = pq.ParquetWriter(temporary, output_schema, compression="zstd", use_dictionary=True)
    input_rows = output_rows = rejected_rows = 0
    try:
        for batch in parquet.iter_batches(batch_size=batch_rows):
            input_rows += batch.num_rows
            enriched, rejected = _append_model_columns(
                batch,
                sequences,
                classification_threshold,
                scaffold_lookup=scaffold_lookup,
            )
            rejected_rows += rejected
            if enriched is not None:
                writer.write_batch(enriched)
                output_rows += enriched.num_rows
    finally:
        writer.close()
    os.replace(temporary, output_path)
    input_sha256 = sha256_file(input_pairs)
    manifest = {
        "schema_version": MODEL_DATASET_SCHEMA_VERSION,
        "input_path": str(input_pairs.resolve()),
        "input_sha256": input_sha256,
        "chembl_database": str(Path(chembl_database).resolve()),
        "chembl_database_sha256": sha256_file(chembl_database),
        "output_path": str(output_path.resolve()),
        "output_sha256": sha256_file(output_path),
        "input_rows": input_rows,
        "output_rows": output_rows,
        "rejected_rows": rejected_rows,
        "mapped_single_protein_targets": len(sequences),
        "quarantined_targets": len(quarantine),
        "classification_threshold": classification_threshold,
        "scaffold_workers": scaffold_workers,
        "precomputed_scaffold_count": len(scaffold_lookup or ()),
        "sequence_mapping_path": str(sequence_mapping_path.resolve()),
        "sequence_mapping_sha256": sha256_file(sequence_mapping_path),
        "sequence_quarantine_path": str(sequence_quarantine_path.resolve()),
        "sequence_quarantine_sha256": sha256_file(sequence_quarantine_path),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
