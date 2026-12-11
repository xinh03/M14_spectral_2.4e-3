from __future__ import annotations

import csv
import hashlib
import itertools
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from rdkit import Chem

from .exporting import export_preview_csv, export_table_to_parquet


NEBULA_COMMIT = "618e7acfe7a39cc615600faebde2448d0a883971"
NEBULA_SOURCE = "https://github.com/xinh03/NeBULA"


@dataclass(frozen=True)
class EmpiricalSubsetRules:
    """Transparent, deliberately conservative non-library selection contract."""

    cut_count: int = 1
    max_variable_heavy_atoms: int = 8
    max_variable_heavy_atom_delta: int = 3
    max_abs_delta_pactivity: float = 1.0
    min_replacement_pairs: int = 10
    min_distinct_assays: int = 3
    min_distinct_targets: int = 2
    min_distinct_contexts: int = 3
    min_activity_conserving_fraction: float = 0.70


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _concrete_rule_side(smarts: str) -> tuple[Chem.Mol, tuple[int, ...]] | None:
    molecule = Chem.MolFromSmarts(smarts)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    labels: list[int] = []
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 0:
            # Only a true wildcard attachment atom is convertible to the dummy atoms
            # in the MMP index. Alternative-element query atoms would otherwise be
            # silently broadened into '*'.
            if "AtomNull" not in atom.DescribeQuery() or atom.GetAtomMapNum() <= 0:
                return None
            labels.append(atom.GetAtomMapNum())
        else:
            # Internal maps encode atom correspondence in SMIRKS, whereas MMP fragment
            # maps encode attachment points. Remove the former before comparison.
            atom.SetAtomMapNum(0)
    if not labels or len(labels) != len(set(labels)) or len(labels) > 3:
        return None
    return molecule, tuple(sorted(labels))


def canonical_rule_variants(smarts_reaction: str) -> set[str]:
    """Convert an executable SMIRKS rule to exact MMP replacement variants.

    The result is direction-independent but preserves simultaneous attachment-point
    correspondence. Rules with non-concrete wildcard queries or incompatible attachment
    sets cannot be used as an exact whitelist and return an empty set.
    """

    parts = [part.strip() for part in smarts_reaction.split(">>")]
    if len(parts) != 2 or not all(parts):
        return set()
    parsed = [_concrete_rule_side(part) for part in parts]
    if any(item is None for item in parsed):
        return set()
    (left, left_labels), (right, right_labels) = parsed  # type: ignore[misc]
    if left_labels != right_labels:
        return set()
    variants: set[str] = set()
    for permutation in itertools.permutations(range(1, len(left_labels) + 1)):
        mapping = dict(zip(left_labels, permutation, strict=True))
        sides: list[str] = []
        for original in (left, right):
            molecule = Chem.Mol(original)
            for atom in molecule.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    atom.SetAtomMapNum(mapping[atom.GetAtomMapNum()])
            sides.append(
                Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
            )
        if sides[0] != sides[1]:
            variants.add(">>".join(sorted(sides)))
    return variants


def load_external_rules(
    connection: sqlite3.Connection,
    rule_csv: str | Path,
    *,
    source_name: str = "NeBULA_Fsp3-rich",
    source_commit: str = NEBULA_COMMIT,
) -> dict[str, int | str]:
    """Compile public SMIRKS into an exact, provenance-bearing replacement whitelist."""

    rule_csv = Path(rule_csv)
    by_replacement: dict[str, list[int]] = {}
    raw_rules = 0
    unmatchable_rules = 0
    with rule_csv.open(newline="", encoding="latin-1") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["smarts_reaction"]:
            raise ValueError("rule CSV must contain exactly the smarts_reaction column")
        for rule_id, row in enumerate(reader, 1):
            raw_rules += 1
            variants = canonical_rule_variants(row["smarts_reaction"])
            if not variants:
                unmatchable_rules += 1
            for replacement in variants:
                by_replacement.setdefault(replacement, []).append(rule_id)

    connection.executescript(
        """
        DROP TABLE IF EXISTS external_bioisostere_rule_variants;
        CREATE TABLE external_bioisostere_rule_variants (
            replacement TEXT PRIMARY KEY,
            source_name TEXT NOT NULL,
            source_commit TEXT NOT NULL,
            source_rule_count INTEGER NOT NULL,
            source_rule_ids_json TEXT NOT NULL
        );
        """
    )
    connection.executemany(
        "INSERT INTO external_bioisostere_rule_variants VALUES (?,?,?,?,?)",
        (
            (
                replacement,
                source_name,
                source_commit,
                len(rule_ids),
                json.dumps(rule_ids, separators=(",", ":")),
            )
            for replacement, rule_ids in sorted(by_replacement.items())
        ),
    )
    connection.commit()
    return {
        "source_name": source_name,
        "source_commit": source_commit,
        "source_sha256": file_sha256(rule_csv),
        "raw_rules": raw_rules,
        "compiled_replacement_variants": len(by_replacement),
        "unmatchable_rules": unmatchable_rules,
    }


def build_assay_replacement_support(connection: sqlite3.Connection) -> int:
    connection.executescript(
        """
        DROP TABLE IF EXISTS assay_replacement_support;
        CREATE TABLE assay_replacement_support AS
        SELECT replacement,
               COUNT(*) AS pair_count,
               COUNT(DISTINCT assay_id) AS assay_count,
               COUNT(DISTINCT target_id) AS target_count,
               COUNT(DISTINCT context_smiles) AS context_count,
               SUM(activity_class='activity-conserving') AS activity_conserving_count,
               SUM(activity_class='potency-improving') AS potency_improving_count,
               SUM(activity_class='potency-reducing') AS potency_reducing_count,
               AVG(activity_class='activity-conserving') AS activity_conserving_fraction,
               AVG(ABS(delta_pactivity)) AS mean_abs_delta_pactivity
        FROM assay_pairs
        GROUP BY replacement;
        CREATE UNIQUE INDEX idx_assay_replacement_support
          ON assay_replacement_support(replacement);
        """
    )
    connection.commit()
    return connection.execute("SELECT count(*) FROM assay_replacement_support").fetchone()[0]


def build_assay_pair_subsets(
    connection: sqlite3.Connection,
    rules: EmpiricalSubsetRules | None = None,
) -> dict[str, int]:
    rules = rules or EmpiricalSubsetRules()
    connection.executescript(
        """
        DROP TABLE IF EXISTS assay_pair_rule_annotations;
        DROP TABLE IF EXISTS assay_pairs_library_subset;
        DROP TABLE IF EXISTS assay_pairs_empirical_subset;
        DROP TABLE IF EXISTS assay_pairs_high_evidence_subset;
        DROP TABLE IF EXISTS assay_pairs_consensus_subset;
        """
    )
    connection.execute(
        """
        CREATE TABLE assay_pair_rule_annotations AS
        SELECT p.compound_pair_key,
               CAST(e.replacement IS NOT NULL AS INTEGER) AS external_rule_match,
               COALESCE(e.source_name, '') AS external_rule_source,
               COALESCE(e.source_rule_count, 0) AS external_rule_count,
               COALESCE(e.source_rule_ids_json, '[]') AS external_rule_ids_json,
               fs.variable_heavy_atoms AS source_variable_heavy_atoms,
               fd.variable_heavy_atoms AS destination_variable_heavy_atoms,
               s.pair_count AS replacement_pair_count,
               s.assay_count AS replacement_assay_count,
               s.target_count AS replacement_target_count,
               s.context_count AS replacement_context_count,
               s.activity_conserving_fraction AS replacement_conserving_fraction,
               s.mean_abs_delta_pactivity AS replacement_mean_abs_delta,
               CAST(
                   p.cut_count = :cut_count
                   AND fs.variable_heavy_atoms <= :max_heavy
                   AND fd.variable_heavy_atoms <= :max_heavy
                   AND ABS(fs.variable_heavy_atoms-fd.variable_heavy_atoms) <= :max_heavy_delta
                   AND ABS(p.delta_pactivity) <= :max_abs_delta
                   AND s.pair_count >= :min_pairs
                   AND s.assay_count >= :min_assays
                   AND s.target_count >= :min_targets
                   AND s.context_count >= :min_contexts
                   AND s.activity_conserving_fraction >= :min_conserving
                 AS INTEGER
               ) AS empirical_recurrent_match,
               CAST(
                   p.evidence_tier='A'
                   AND p.cut_count = :cut_count
                   AND fs.variable_heavy_atoms <= :max_heavy
                   AND fd.variable_heavy_atoms <= :max_heavy
                   AND ABS(fs.variable_heavy_atoms-fd.variable_heavy_atoms) <= :max_heavy_delta
                   AND ABS(p.delta_pactivity) <= :max_abs_delta
                 AS INTEGER
               ) AS high_measurement_evidence_match
        FROM assay_pairs p
        JOIN assay_replacement_support s ON s.replacement=p.replacement
        JOIN fragmentations fs
          ON fs.molecule_id=p.source_molecule_id
         AND fs.context_smiles=p.context_smiles
         AND fs.variable_smiles=p.source_fragment
         AND fs.cut_count=p.cut_count
        JOIN fragmentations fd
          ON fd.molecule_id=p.destination_molecule_id
         AND fd.context_smiles=p.context_smiles
         AND fd.variable_smiles=p.destination_fragment
         AND fd.cut_count=p.cut_count
        LEFT JOIN external_bioisostere_rule_variants e ON e.replacement=p.replacement
        WHERE e.replacement IS NOT NULL
           OR (
               p.cut_count = :cut_count
               AND fs.variable_heavy_atoms <= :max_heavy
               AND fd.variable_heavy_atoms <= :max_heavy
               AND ABS(fs.variable_heavy_atoms-fd.variable_heavy_atoms) <= :max_heavy_delta
               AND ABS(p.delta_pactivity) <= :max_abs_delta
               AND (
                   p.evidence_tier='A'
                   OR (
                       s.pair_count >= :min_pairs
                       AND s.assay_count >= :min_assays
                       AND s.target_count >= :min_targets
                       AND s.context_count >= :min_contexts
                       AND s.activity_conserving_fraction >= :min_conserving
                   )
               )
           )
        """,
        {
            "cut_count": rules.cut_count,
            "max_heavy": rules.max_variable_heavy_atoms,
            "max_heavy_delta": rules.max_variable_heavy_atom_delta,
            "max_abs_delta": rules.max_abs_delta_pactivity,
            "min_pairs": rules.min_replacement_pairs,
            "min_assays": rules.min_distinct_assays,
            "min_targets": rules.min_distinct_targets,
            "min_contexts": rules.min_distinct_contexts,
            "min_conserving": rules.min_activity_conserving_fraction,
        },
    )
    connection.executescript(
        """
        CREATE UNIQUE INDEX idx_assay_pair_rule_annotations
          ON assay_pair_rule_annotations(compound_pair_key);

        CREATE TABLE assay_pairs_library_subset AS
        SELECT p.*, a.external_rule_source, a.external_rule_count,
               a.external_rule_ids_json, a.source_variable_heavy_atoms,
               a.destination_variable_heavy_atoms, a.replacement_pair_count,
               a.replacement_assay_count, a.replacement_target_count,
               a.replacement_context_count, a.replacement_conserving_fraction,
               a.replacement_mean_abs_delta
        FROM assay_pair_rule_annotations a
        JOIN assay_pairs p USING(compound_pair_key)
        WHERE a.external_rule_match=1;

        CREATE TABLE assay_pairs_empirical_subset AS
        SELECT p.*, a.external_rule_match, a.external_rule_source,
               a.source_variable_heavy_atoms, a.destination_variable_heavy_atoms,
               a.replacement_pair_count, a.replacement_assay_count,
               a.replacement_target_count, a.replacement_context_count,
               a.replacement_conserving_fraction, a.replacement_mean_abs_delta
        FROM assay_pair_rule_annotations a
        JOIN assay_pairs p USING(compound_pair_key)
        WHERE a.empirical_recurrent_match=1;

        CREATE TABLE assay_pairs_high_evidence_subset AS
        SELECT p.*, a.external_rule_match, a.external_rule_source,
               a.source_variable_heavy_atoms, a.destination_variable_heavy_atoms,
               a.replacement_pair_count, a.replacement_assay_count,
               a.replacement_target_count, a.replacement_context_count,
               a.replacement_conserving_fraction, a.replacement_mean_abs_delta
        FROM assay_pair_rule_annotations a
        JOIN assay_pairs p USING(compound_pair_key)
        WHERE a.high_measurement_evidence_match=1;

        CREATE TABLE assay_pairs_consensus_subset AS
        SELECT p.*, a.external_rule_source, a.external_rule_count,
               a.external_rule_ids_json, a.source_variable_heavy_atoms,
               a.destination_variable_heavy_atoms, a.replacement_pair_count,
               a.replacement_assay_count, a.replacement_target_count,
               a.replacement_context_count, a.replacement_conserving_fraction,
               a.replacement_mean_abs_delta,
               a.high_measurement_evidence_match
        FROM assay_pair_rule_annotations a
        JOIN assay_pairs p USING(compound_pair_key)
        WHERE a.external_rule_match=1 AND a.empirical_recurrent_match=1;
        """
    )
    for table in (
        "assay_pairs_library_subset",
        "assay_pairs_empirical_subset",
        "assay_pairs_high_evidence_subset",
        "assay_pairs_consensus_subset",
    ):
        connection.execute(
            f"CREATE UNIQUE INDEX idx_{table}_pair ON {table}(compound_pair_key)"
        )
        connection.execute(
            f"CREATE INDEX idx_{table}_replacement ON {table}(replacement)"
        )
    connection.commit()
    counts = {
        table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in (
            "assay_pairs_library_subset",
            "assay_pairs_empirical_subset",
            "assay_pairs_high_evidence_subset",
            "assay_pairs_consensus_subset",
        )
    }
    counts["assay_replacement_support"] = connection.execute(
        "SELECT count(*) FROM assay_replacement_support"
    ).fetchone()[0]
    counts["annotated_union"] = connection.execute(
        "SELECT count(*) FROM assay_pair_rule_annotations"
    ).fetchone()[0]
    return counts


def export_rule_subsets(
    connection: sqlite3.Connection,
    output_dir: str | Path,
    *,
    batch_size: int = 50_000,
) -> dict[str, int]:
    output = Path(output_dir)
    tables = (
        "assay_pairs_library_subset",
        "assay_pairs_empirical_subset",
        "assay_pairs_high_evidence_subset",
        "assay_pairs_consensus_subset",
    )
    counts = {
        table: export_table_to_parquet(
            connection, table, output / f"{table}.parquet", batch_size
        )
        for table in tables
    }
    for table in tables:
        export_preview_csv(
            connection, table, output / "preview" / f"{table}.csv", limit=1_000
        )
    (output / "rule_subset_counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return counts


def build_and_export_rule_subsets(
    connection: sqlite3.Connection,
    rule_csv: str | Path,
    output_dir: str | Path,
    *,
    rules: EmpiricalSubsetRules | None = None,
    batch_size: int = 50_000,
) -> dict:
    rules = rules or EmpiricalSubsetRules()
    external = load_external_rules(connection, rule_csv)
    support_rows = build_assay_replacement_support(connection)
    subset_counts = build_assay_pair_subsets(connection, rules)
    export_counts = export_rule_subsets(connection, output_dir, batch_size=batch_size)
    report = {
        "external_rules": external,
        "empirical_rules": asdict(rules),
        "support_rows": support_rows,
        "subset_counts": subset_counts,
        "export_counts": export_counts,
    }
    Path("results/rule_subset_build.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report

