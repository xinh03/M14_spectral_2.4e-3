from __future__ import annotations

import collections
import itertools
import sqlite3
from pathlib import Path
from typing import Iterable

from .activity import RejectedActivity, curate_activity, summarize_assays, summarize_replicates
from .config import PipelineConfig
from .workspace import add_rejections, set_metadata, set_metric


REQUIRED_SCHEMA = {
    "activities": {
        "activity_id", "assay_id", "molregno", "standard_relation", "standard_value",
        "standard_units", "standard_type", "data_validity_comment", "potential_duplicate",
        "pchembl_value", "doc_id",
    },
    "assays": {"assay_id", "tid", "confidence_score", "chembl_id", "assay_type"},
    "target_dictionary": {"tid", "chembl_id", "pref_name", "target_type", "organism"},
    "molecule_hierarchy": {"molregno", "parent_molregno"},
    "molecule_dictionary": {"molregno", "chembl_id", "structure_type"},
    "compound_structures": {"molregno", "canonical_smiles", "standard_inchi_key"},
    "compound_properties": {"molregno", "full_mwt", "heavy_atoms"},
    "version": {"name", "creation_date", "comments"},
}


def open_chembl_readonly(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def validate_chembl_schema(connection: sqlite3.Connection) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    for table, required in REQUIRED_SCHEMA.items():
        columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        absent = sorted(required - columns)
        if absent:
            missing[table] = absent
    if missing:
        raise ValueError(f"incompatible ChEMBL schema; missing fields: {missing}")
    return {table: sorted(fields) for table, fields in REQUIRED_SCHEMA.items()}


def _placeholders(values: Iterable[str]) -> str:
    return ",".join("?" for _ in values)


def curate_chembl_activities(
    source_path: str | Path,
    workspace: sqlite3.Connection,
    config: PipelineConfig,
) -> dict[str, int]:
    source = open_chembl_readonly(source_path)
    validate_chembl_schema(source)
    version = [dict(row) for row in source.execute("SELECT * FROM version")]
    set_metadata(workspace, "chembl_version_table", version)
    set_metadata(workspace, "config", config.__dict__)
    workspace.executescript(
        """
        DROP TABLE IF EXISTS curated_activity;
        CREATE TABLE curated_activity (
            activity_id INTEGER PRIMARY KEY,
            assay_id INTEGER NOT NULL,
            assay_chembl_id TEXT NOT NULL,
            assay_type TEXT,
            confidence_score INTEGER,
            target_id INTEGER NOT NULL,
            target_chembl_id TEXT NOT NULL,
            target_name TEXT,
            target_type TEXT,
            target_organism TEXT,
            molecule_id TEXT NOT NULL,
            canonical_smiles TEXT NOT NULL,
            standard_inchi_key TEXT,
            full_mwt REAL,
            heavy_atoms INTEGER,
            standard_type TEXT NOT NULL,
            pactivity REAL NOT NULL,
            value_molar REAL,
            pactivity_source TEXT NOT NULL,
            source_pchembl REAL,
            source_standard_value REAL,
            source_standard_units TEXT,
            doc_id INTEGER
        );
        """
    )
    endpoints = tuple(config.supported_standard_types)
    query = f"""
        SELECT
            act.activity_id, act.assay_id, ass.chembl_id AS assay_chembl_id,
            ass.assay_type, ass.confidence_score,
            td.tid AS target_id, td.chembl_id AS target_chembl_id,
            td.pref_name AS target_name, td.target_type, td.organism AS target_organism,
            parent_md.chembl_id AS molecule_id,
            cs.canonical_smiles, cs.standard_inchi_key,
            cp.full_mwt, cp.heavy_atoms,
            UPPER(act.standard_type) AS standard_type,
            act.standard_relation, act.standard_value, act.standard_units,
            act.pchembl_value, act.data_validity_comment, act.potential_duplicate,
            act.doc_id
        FROM activities act
        JOIN assays ass ON ass.assay_id = act.assay_id
        JOIN target_dictionary td ON td.tid = ass.tid
        LEFT JOIN molecule_hierarchy mh ON mh.molregno = act.molregno
        JOIN molecule_dictionary parent_md
          ON parent_md.molregno = COALESCE(mh.parent_molregno, act.molregno)
        JOIN compound_structures cs ON cs.molregno = parent_md.molregno
        LEFT JOIN compound_properties cp ON cp.molregno = parent_md.molregno
        WHERE UPPER(act.standard_type) IN ({_placeholders(endpoints)})
          AND act.standard_relation = ?
          AND act.data_validity_comment IS NULL
          AND COALESCE(act.potential_duplicate, 0) = 0
          AND ass.confidence_score >= ?
          AND cs.canonical_smiles IS NOT NULL
          AND INSTR(cs.canonical_smiles, '.') = 0
          AND parent_md.structure_type = 'MOL'
          AND (cp.full_mwt IS NULL OR cp.full_mwt <= ?)
    """
    params = (*endpoints, config.required_standard_relation, config.min_assay_confidence_score,
              config.max_molecular_weight)
    cursor = source.execute(query, params)
    insert_sql = """
        INSERT INTO curated_activity VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
    """
    accepted = 0
    scanned = 0
    rejection_counts: collections.Counter[str] = collections.Counter()
    batch: list[tuple] = []
    while True:
        rows = cursor.fetchmany(config.batch_size)
        if not rows:
            break
        for row in rows:
            scanned += 1
            result = curate_activity(dict(row), config)
            if isinstance(result, RejectedActivity):
                rejection_counts[result.reason] += 1
                continue
            batch.append(
                (
                    row["activity_id"], row["assay_id"], row["assay_chembl_id"],
                    row["assay_type"], row["confidence_score"], row["target_id"],
                    row["target_chembl_id"], row["target_name"], row["target_type"],
                    row["target_organism"], row["molecule_id"], row["canonical_smiles"],
                    row["standard_inchi_key"], row["full_mwt"], row["heavy_atoms"],
                    row["standard_type"], result.pactivity, result.value_molar,
                    result.pactivity_source, row["pchembl_value"], row["standard_value"],
                    row["standard_units"], row["doc_id"],
                )
            )
            accepted += 1
        if batch:
            workspace.executemany(insert_sql, batch)
            workspace.commit()
            batch.clear()
    workspace.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_curated_assay
          ON curated_activity(assay_id,target_id,standard_type,molecule_id);
        CREATE INDEX IF NOT EXISTS idx_curated_target
          ON curated_activity(target_id,target_organism,standard_type,molecule_id,assay_id);
        CREATE INDEX IF NOT EXISTS idx_curated_molecule ON curated_activity(molecule_id);
        """
    )
    set_metric(workspace, "curate", "sql_prefilter_rows", scanned)
    set_metric(workspace, "curate", "accepted_rows", accepted)
    add_rejections(workspace, "curate", dict(rejection_counts))
    workspace.commit()
    source.close()
    return {"scanned": scanned, "accepted": accepted, **dict(rejection_counts)}


def _group_rows(cursor: sqlite3.Cursor, key_fields: tuple[str, ...]):
    return itertools.groupby(cursor, key=lambda row: tuple(row[field] for field in key_fields))


def aggregate_assay_compounds(
    workspace: sqlite3.Connection, config: PipelineConfig
) -> int:
    workspace.executescript(
        """
        DROP TABLE IF EXISTS assay_compound;
        CREATE TABLE assay_compound (
            assay_id INTEGER NOT NULL,
            assay_chembl_id TEXT NOT NULL,
            assay_type TEXT,
            target_id INTEGER NOT NULL,
            target_chembl_id TEXT NOT NULL,
            target_name TEXT,
            target_type TEXT,
            target_organism TEXT,
            standard_type TEXT NOT NULL,
            molecule_id TEXT NOT NULL,
            canonical_smiles TEXT NOT NULL,
            standard_inchi_key TEXT,
            n_measurements INTEGER NOT NULL,
            pactivity_median REAL NOT NULL,
            pactivity_mad REAL NOT NULL,
            pactivity_min REAL NOT NULL,
            pactivity_max REAL NOT NULL,
            PRIMARY KEY(assay_id, target_id, standard_type, molecule_id)
        );
        """
    )
    fields = (
        "assay_id", "target_id", "standard_type", "molecule_id",
    )
    cursor = workspace.execute(
        """
        SELECT * FROM curated_activity
        ORDER BY assay_id,target_id,standard_type,molecule_id,activity_id
        """
    )
    output = []
    count = 0
    sql = "INSERT INTO assay_compound VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    for _, grouped in _group_rows(cursor, fields):
        rows = list(grouped)
        first = rows[0]
        summary = summarize_replicates(row["pactivity"] for row in rows)
        output.append(
            (
                first["assay_id"], first["assay_chembl_id"], first["assay_type"],
                first["target_id"], first["target_chembl_id"], first["target_name"],
                first["target_type"], first["target_organism"], first["standard_type"],
                first["molecule_id"], first["canonical_smiles"], first["standard_inchi_key"],
                summary["n_measurements"], summary["pactivity_median"],
                summary["pactivity_mad"], summary["pactivity_min"], summary["pactivity_max"],
            )
        )
        count += 1
        if len(output) >= config.batch_size:
            workspace.executemany(sql, output)
            workspace.commit()
            output.clear()
    if output:
        workspace.executemany(sql, output)
    workspace.executescript(
        """
        CREATE INDEX idx_assay_compound_molecule ON assay_compound(molecule_id);
        CREATE INDEX idx_assay_compound_group
          ON assay_compound(assay_id,target_id,standard_type);
        """
    )
    set_metric(workspace, "aggregate_assay", "rows", count)
    workspace.commit()
    return count


def aggregate_target_compounds(
    workspace: sqlite3.Connection, config: PipelineConfig
) -> int:
    workspace.executescript(
        """
        DROP TABLE IF EXISTS target_compound;
        CREATE TABLE target_compound (
            target_id INTEGER NOT NULL,
            target_chembl_id TEXT NOT NULL,
            target_name TEXT,
            target_type TEXT,
            target_organism TEXT NOT NULL,
            standard_type TEXT NOT NULL,
            molecule_id TEXT NOT NULL,
            canonical_smiles TEXT NOT NULL,
            standard_inchi_key TEXT,
            n_assays INTEGER NOT NULL,
            pactivity_median REAL NOT NULL,
            pactivity_iqr REAL NOT NULL,
            pactivity_min REAL NOT NULL,
            pactivity_max REAL NOT NULL,
            PRIMARY KEY(target_id,target_organism,standard_type,molecule_id)
        );
        """
    )
    fields = ("target_id", "target_organism", "standard_type", "molecule_id")
    cursor = workspace.execute(
        """
        SELECT * FROM assay_compound
        ORDER BY target_id,target_organism,standard_type,molecule_id,assay_id
        """
    )
    output = []
    count = 0
    sql = "INSERT INTO target_compound VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    for _, grouped in _group_rows(cursor, fields):
        rows = list(grouped)
        first = rows[0]
        summary = summarize_assays(row["pactivity_median"] for row in rows)
        output.append(
            (
                first["target_id"], first["target_chembl_id"], first["target_name"],
                first["target_type"], first["target_organism"] or "unknown",
                first["standard_type"], first["molecule_id"], first["canonical_smiles"],
                first["standard_inchi_key"], summary["n_assays"],
                summary["pactivity_median"], summary["pactivity_iqr"],
                summary["pactivity_min"], summary["pactivity_max"],
            )
        )
        count += 1
        if len(output) >= config.batch_size:
            workspace.executemany(sql, output)
            workspace.commit()
            output.clear()
    if output:
        workspace.executemany(sql, output)
    workspace.executescript(
        """
        CREATE INDEX idx_target_compound_molecule ON target_compound(molecule_id);
        CREATE INDEX idx_target_compound_group
          ON target_compound(target_id,target_organism,standard_type);
        """
    )
    set_metric(workspace, "aggregate_target", "rows", count)
    workspace.commit()
    return count
