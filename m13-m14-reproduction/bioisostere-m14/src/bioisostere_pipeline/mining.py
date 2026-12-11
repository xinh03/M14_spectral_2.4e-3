from __future__ import annotations

import collections
import concurrent.futures
import itertools
import multiprocessing as mp
import sqlite3
from typing import Iterable

from .config import PipelineConfig
from .fragments import fragment_molecule
from .pairs import build_candidate_pair
from .workspace import add_rejections, set_metric


def _fragment_task(arguments: tuple) -> tuple[str, str, list]:
    """Pure worker task; SQLite access remains in the parent process."""
    molecule_id, smiles, max_cuts, max_cut_bonds, max_heavy, max_fraction = arguments
    return (
        molecule_id,
        smiles,
        fragment_molecule(
            smiles,
            max_cuts=max_cuts,
            max_cut_bonds=max_cut_bonds,
            max_variable_heavy_atoms=max_heavy,
            max_variable_fraction=max_fraction,
        ),
    )


def _fragment_arguments(row: sqlite3.Row, config: PipelineConfig) -> tuple:
    return (
        row["molecule_id"], row["canonical_smiles"], config.max_cuts,
        config.max_cut_bonds, config.max_variable_heavy_atoms,
        config.max_variable_fraction,
    )


def _parallel_fragment_results(cursor, config: PipelineConfig):
    """Bounded ordered process map without reading SQLite from a feeder thread."""
    context = mp.get_context("spawn")
    window = config.fragment_workers * 4
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=config.fragment_workers, mp_context=context
    ) as executor:
        pending: collections.deque = collections.deque()
        for _ in range(window):
            row = cursor.fetchone()
            if row is None:
                break
            pending.append(executor.submit(_fragment_task, _fragment_arguments(row, config)))
        while pending:
            yield pending.popleft().result()
            row = cursor.fetchone()
            if row is not None:
                pending.append(
                    executor.submit(_fragment_task, _fragment_arguments(row, config))
                )


def build_fragment_index(
    workspace: sqlite3.Connection, config: PipelineConfig, *, resume: bool = False
) -> dict[str, int]:
    table_exists = workspace.execute(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='fragmentations'"
    ).fetchone()[0]
    if table_exists and not resume:
        workspace.execute("DROP TABLE fragmentations")
        workspace.execute("DELETE FROM stage_metrics WHERE stage='fragment'")
        workspace.execute("DELETE FROM rejection_counts WHERE stage='fragment'")
        workspace.commit()
        table_exists = 0
    if not table_exists:
        workspace.executescript(
            """
        CREATE TABLE fragmentations (
            molecule_id TEXT NOT NULL,
            canonical_smiles TEXT NOT NULL,
            context_smiles TEXT NOT NULL,
            variable_smiles TEXT NOT NULL,
            cut_count INTEGER NOT NULL,
            context_heavy_atoms INTEGER NOT NULL,
            variable_heavy_atoms INTEGER NOT NULL,
            reconstruction_ok INTEGER NOT NULL CHECK(reconstruction_ok = 1),
            PRIMARY KEY(molecule_id,context_smiles,variable_smiles,cut_count)
        );
            """
        )
    progress = workspace.execute(
        "SELECT value FROM stage_metrics "
        "WHERE stage='fragment' AND metric='molecules_processed'"
    ).fetchone()
    resume_at = int(progress[0]) if table_exists and resume and progress is not None else 0
    cursor = workspace.execute(
        """
        SELECT molecule_id, MIN(canonical_smiles) AS canonical_smiles
        FROM assay_compound GROUP BY molecule_id ORDER BY molecule_id
        LIMIT -1 OFFSET ?
        """,
        (resume_at,),
    )
    sql = "INSERT OR IGNORE INTO fragmentations VALUES (?,?,?,?,?,?,?,?)"
    inserted = workspace.execute("SELECT count(*) FROM fragmentations").fetchone()[0]
    molecules = resume_at
    rejects: collections.Counter[str] = collections.Counter()
    rejects["no_valid_fragmentation"] = 0
    if resume_at:
        molecules_with_records = workspace.execute(
            "SELECT count(DISTINCT molecule_id) FROM fragmentations"
        ).fetchone()[0]
        rejects["no_valid_fragmentation"] = resume_at - molecules_with_records
    batch: list[tuple] = []
    if config.fragment_workers > 1:
        # Spawn avoids inheriting the live SQLite connection into RDKit workers.
        results = _parallel_fragment_results(cursor, config)
    else:
        results = (
            _fragment_task(_fragment_arguments(row, config)) for row in cursor
        )
    for molecule_id, molecule_smiles, fragments in results:
        molecules += 1
        if not fragments:
            rejects["no_valid_fragmentation"] += 1
            continue
        for record in fragments:
            batch.append(
                (
                    molecule_id, molecule_smiles, record.context_smiles,
                    record.variable_smiles, record.cut_count, record.context_heavy_atoms,
                    record.variable_heavy_atoms, int(record.reconstruction_ok),
                )
            )
            inserted += 1
        if (
            len(batch) >= config.batch_size
            or molecules % config.fragment_commit_interval == 0
        ) and batch:
            workspace.executemany(sql, batch)
            set_metric(workspace, "fragment", "molecules_processed", molecules)
            workspace.commit()
            batch.clear()
    if batch:
        workspace.executemany(sql, batch)
    workspace.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_fragment_molecule ON fragmentations(molecule_id);
        CREATE INDEX IF NOT EXISTS idx_fragment_context
          ON fragmentations(context_smiles,cut_count,molecule_id);
        """
    )
    inserted = workspace.execute("SELECT count(*) FROM fragmentations").fetchone()[0]
    set_metric(workspace, "fragment", "molecules", molecules)
    set_metric(workspace, "fragment", "molecules_processed", molecules)
    set_metric(workspace, "fragment", "fragmentations", inserted)
    add_rejections(workspace, "fragment", dict(rejects))
    workspace.commit()
    return {"molecules": molecules, "fragmentations": inserted, **dict(rejects)}


def _chunks(values: list[tuple], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _assay_pair_schema(workspace: sqlite3.Connection) -> None:
    workspace.executescript(
        """
        DROP TABLE IF EXISTS assay_pairs;
        CREATE TABLE assay_pairs (
            compound_pair_key TEXT PRIMARY KEY,
            pair_id TEXT NOT NULL,
            assay_id INTEGER NOT NULL,
            assay_chembl_id TEXT NOT NULL,
            target_id INTEGER NOT NULL,
            target_chembl_id TEXT NOT NULL,
            target_name TEXT,
            target_type TEXT,
            target_organism TEXT,
            standard_type TEXT NOT NULL,
            context_smiles TEXT NOT NULL,
            cut_count INTEGER NOT NULL,
            source_molecule_id TEXT NOT NULL,
            destination_molecule_id TEXT NOT NULL,
            source_smiles TEXT NOT NULL,
            destination_smiles TEXT NOT NULL,
            source_fragment TEXT NOT NULL,
            destination_fragment TEXT NOT NULL,
            replacement TEXT NOT NULL,
            source_pactivity REAL NOT NULL,
            destination_pactivity REAL NOT NULL,
            delta_pactivity REAL NOT NULL,
            fold_change REAL NOT NULL,
            activity_class TEXT NOT NULL,
            evidence_tier TEXT NOT NULL,
            source_n_measurements INTEGER NOT NULL,
            destination_n_measurements INTEGER NOT NULL,
            source_pactivity_mad REAL NOT NULL,
            destination_pactivity_mad REAL NOT NULL,
            variable_heavy_total INTEGER NOT NULL
        );
        """
    )


def _target_pair_schema(workspace: sqlite3.Connection) -> None:
    workspace.executescript(
        """
        DROP TABLE IF EXISTS target_pairs;
        CREATE TABLE target_pairs (
            compound_pair_key TEXT PRIMARY KEY,
            pair_id TEXT NOT NULL,
            target_id INTEGER NOT NULL,
            target_chembl_id TEXT NOT NULL,
            target_name TEXT,
            target_type TEXT,
            target_organism TEXT NOT NULL,
            standard_type TEXT NOT NULL,
            context_smiles TEXT NOT NULL,
            cut_count INTEGER NOT NULL,
            source_molecule_id TEXT NOT NULL,
            destination_molecule_id TEXT NOT NULL,
            source_smiles TEXT NOT NULL,
            destination_smiles TEXT NOT NULL,
            source_fragment TEXT NOT NULL,
            destination_fragment TEXT NOT NULL,
            replacement TEXT NOT NULL,
            source_pactivity REAL NOT NULL,
            destination_pactivity REAL NOT NULL,
            delta_pactivity REAL NOT NULL,
            fold_change REAL NOT NULL,
            activity_class TEXT NOT NULL,
            evidence_tier TEXT NOT NULL,
            source_n_assays INTEGER NOT NULL,
            destination_n_assays INTEGER NOT NULL,
            source_pactivity_iqr REAL NOT NULL,
            destination_pactivity_iqr REAL NOT NULL,
            variable_heavy_total INTEGER NOT NULL
        );
        """
    )


def _pair_key(parts: Iterable[object]) -> str:
    import hashlib

    return hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:24]


def build_assay_pairs(
    workspace: sqlite3.Connection, config: PipelineConfig
) -> dict[str, int]:
    _assay_pair_schema(workspace)
    cursor = workspace.execute(
        """
        SELECT a.*, f.context_smiles, f.variable_smiles, f.cut_count,
               f.variable_heavy_atoms
        FROM assay_compound a
        JOIN fragmentations f ON f.molecule_id = a.molecule_id
        ORDER BY a.assay_id,a.target_id,a.standard_type,f.context_smiles,f.cut_count,
                 a.molecule_id,f.variable_smiles
        """
    )
    group_fields = ("assay_id", "target_id", "standard_type", "context_smiles", "cut_count")
    insert = """
        INSERT INTO assay_pairs VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
        ON CONFLICT(compound_pair_key) DO UPDATE SET
            pair_id=excluded.pair_id,
            context_smiles=excluded.context_smiles,
            cut_count=excluded.cut_count,
            source_molecule_id=excluded.source_molecule_id,
            destination_molecule_id=excluded.destination_molecule_id,
            source_smiles=excluded.source_smiles,
            destination_smiles=excluded.destination_smiles,
            source_fragment=excluded.source_fragment,
            destination_fragment=excluded.destination_fragment,
            replacement=excluded.replacement,
            source_pactivity=excluded.source_pactivity,
            destination_pactivity=excluded.destination_pactivity,
            delta_pactivity=excluded.delta_pactivity,
            fold_change=excluded.fold_change,
            activity_class=excluded.activity_class,
            evidence_tier=excluded.evidence_tier,
            source_n_measurements=excluded.source_n_measurements,
            destination_n_measurements=excluded.destination_n_measurements,
            source_pactivity_mad=excluded.source_pactivity_mad,
            destination_pactivity_mad=excluded.destination_pactivity_mad,
            variable_heavy_total=excluded.variable_heavy_total
        WHERE excluded.variable_heavy_total < assay_pairs.variable_heavy_total
           OR (excluded.variable_heavy_total = assay_pairs.variable_heavy_total
               AND excluded.cut_count < assay_pairs.cut_count)
           OR (excluded.variable_heavy_total = assay_pairs.variable_heavy_total
               AND excluded.cut_count = assay_pairs.cut_count
               AND excluded.context_smiles < assay_pairs.context_smiles)
    """
    candidate_count = 0
    max_group = 0
    batch: list[tuple] = []
    for key, grouped in itertools.groupby(cursor, key=lambda row: tuple(row[f] for f in group_fields)):
        rows = list(grouped)
        max_group = max(max_group, len(rows))
        for left, right in itertools.combinations(rows, 2):
            if (
                left["molecule_id"] == right["molecule_id"]
                or left["variable_smiles"] == right["variable_smiles"]
            ):
                continue
            left_d = dict(left)
            right_d = dict(right)
            pair = build_candidate_pair(
                left_d, right_d, layer="assay",
                group_key="|".join(map(str, key[:3])), context_smiles=key[3],
                conserving_limit=config.activity_conserving_delta,
            )
            source = left if left["molecule_id"] == pair.source_molecule_id else right
            destination = right if source is left else left
            unordered_molecules = sorted(
                (pair.source_molecule_id, pair.destination_molecule_id)
            )
            compound_key = _pair_key(
                ("assay", key[0], key[2], *unordered_molecules)
            )
            batch.append(
                (
                    compound_key, pair.pair_id, source["assay_id"], source["assay_chembl_id"],
                    source["target_id"], source["target_chembl_id"], source["target_name"],
                    source["target_type"], source["target_organism"], source["standard_type"],
                    key[3], key[4], pair.source_molecule_id, pair.destination_molecule_id,
                    source["canonical_smiles"], destination["canonical_smiles"],
                    pair.source_fragment, pair.destination_fragment, pair.replacement,
                    source["pactivity_median"], destination["pactivity_median"],
                    pair.delta_pactivity, pair.fold_change, pair.activity_class,
                    pair.evidence_tier, source["n_measurements"], destination["n_measurements"],
                    source["pactivity_mad"], destination["pactivity_mad"],
                    source["variable_heavy_atoms"] + destination["variable_heavy_atoms"],
                )
            )
            candidate_count += 1
            if len(batch) >= config.batch_size:
                workspace.executemany(insert, batch)
                workspace.commit()
                batch.clear()
    if batch:
        for chunk in _chunks(batch, config.batch_size):
            workspace.executemany(insert, chunk)
    workspace.executescript(
        """
        CREATE INDEX idx_assay_pairs_replacement ON assay_pairs(replacement);
        CREATE INDEX idx_assay_pairs_target ON assay_pairs(target_id,standard_type);
        CREATE INDEX idx_assay_pairs_assay ON assay_pairs(assay_id,standard_type);
        """
    )
    final_count = workspace.execute("SELECT count(*) FROM assay_pairs").fetchone()[0]
    set_metric(workspace, "pair_assay", "candidate_interpretations", candidate_count)
    set_metric(workspace, "pair_assay", "deduplicated_pairs", final_count)
    set_metric(workspace, "pair_assay", "max_context_group_size", max_group)
    workspace.commit()
    return {"candidate_interpretations": candidate_count, "pairs": final_count,
            "max_context_group_size": max_group}


def build_target_pairs(
    workspace: sqlite3.Connection, config: PipelineConfig
) -> dict[str, int]:
    _target_pair_schema(workspace)
    cursor = workspace.execute(
        """
        SELECT t.*, f.context_smiles, f.variable_smiles, f.cut_count,
               f.variable_heavy_atoms
        FROM target_compound t
        JOIN fragmentations f ON f.molecule_id = t.molecule_id
        ORDER BY t.target_id,t.target_organism,t.standard_type,f.context_smiles,
                 f.cut_count,t.molecule_id,f.variable_smiles
        """
    )
    group_fields = (
        "target_id", "target_organism", "standard_type", "context_smiles", "cut_count"
    )
    insert = """
        INSERT INTO target_pairs VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
        ON CONFLICT(compound_pair_key) DO UPDATE SET
            pair_id=excluded.pair_id,
            context_smiles=excluded.context_smiles,
            cut_count=excluded.cut_count,
            source_molecule_id=excluded.source_molecule_id,
            destination_molecule_id=excluded.destination_molecule_id,
            source_smiles=excluded.source_smiles,
            destination_smiles=excluded.destination_smiles,
            source_fragment=excluded.source_fragment,
            destination_fragment=excluded.destination_fragment,
            replacement=excluded.replacement,
            source_pactivity=excluded.source_pactivity,
            destination_pactivity=excluded.destination_pactivity,
            delta_pactivity=excluded.delta_pactivity,
            fold_change=excluded.fold_change,
            activity_class=excluded.activity_class,
            evidence_tier=excluded.evidence_tier,
            source_n_assays=excluded.source_n_assays,
            destination_n_assays=excluded.destination_n_assays,
            source_pactivity_iqr=excluded.source_pactivity_iqr,
            destination_pactivity_iqr=excluded.destination_pactivity_iqr,
            variable_heavy_total=excluded.variable_heavy_total
        WHERE excluded.variable_heavy_total < target_pairs.variable_heavy_total
           OR (excluded.variable_heavy_total = target_pairs.variable_heavy_total
               AND excluded.cut_count < target_pairs.cut_count)
           OR (excluded.variable_heavy_total = target_pairs.variable_heavy_total
               AND excluded.cut_count = target_pairs.cut_count
               AND excluded.context_smiles < target_pairs.context_smiles)
    """
    candidate_count = 0
    max_group = 0
    batch: list[tuple] = []
    for key, grouped in itertools.groupby(cursor, key=lambda row: tuple(row[f] for f in group_fields)):
        rows = list(grouped)
        max_group = max(max_group, len(rows))
        for left, right in itertools.combinations(rows, 2):
            if (
                left["molecule_id"] == right["molecule_id"]
                or left["variable_smiles"] == right["variable_smiles"]
            ):
                continue
            pair = build_candidate_pair(
                dict(left), dict(right), layer="target",
                group_key="|".join(map(str, key[:3])), context_smiles=key[3],
                conserving_limit=config.activity_conserving_delta,
                heterogeneity_warning=config.target_heterogeneity_iqr_warning,
            )
            source = left if left["molecule_id"] == pair.source_molecule_id else right
            destination = right if source is left else left
            unordered_molecules = sorted(
                (pair.source_molecule_id, pair.destination_molecule_id)
            )
            compound_key = _pair_key(
                ("target", key[0], key[1], key[2], *unordered_molecules)
            )
            batch.append(
                (
                    compound_key, pair.pair_id, source["target_id"],
                    source["target_chembl_id"], source["target_name"], source["target_type"],
                    source["target_organism"], source["standard_type"], key[3], key[4],
                    pair.source_molecule_id, pair.destination_molecule_id,
                    source["canonical_smiles"], destination["canonical_smiles"],
                    pair.source_fragment, pair.destination_fragment, pair.replacement,
                    source["pactivity_median"], destination["pactivity_median"],
                    pair.delta_pactivity, pair.fold_change, pair.activity_class,
                    pair.evidence_tier, source["n_assays"], destination["n_assays"],
                    source["pactivity_iqr"], destination["pactivity_iqr"],
                    source["variable_heavy_atoms"] + destination["variable_heavy_atoms"],
                )
            )
            candidate_count += 1
            if len(batch) >= config.batch_size:
                workspace.executemany(insert, batch)
                workspace.commit()
                batch.clear()
    if batch:
        for chunk in _chunks(batch, config.batch_size):
            workspace.executemany(insert, chunk)
    workspace.executescript(
        """
        CREATE INDEX idx_target_pairs_replacement ON target_pairs(replacement);
        CREATE INDEX idx_target_pairs_target ON target_pairs(target_id,standard_type);
        """
    )
    final_count = workspace.execute("SELECT count(*) FROM target_pairs").fetchone()[0]
    set_metric(workspace, "pair_target", "candidate_interpretations", candidate_count)
    set_metric(workspace, "pair_target", "deduplicated_pairs", final_count)
    set_metric(workspace, "pair_target", "max_context_group_size", max_group)
    workspace.commit()
    return {"candidate_interpretations": candidate_count, "pairs": final_count,
            "max_context_group_size": max_group}
