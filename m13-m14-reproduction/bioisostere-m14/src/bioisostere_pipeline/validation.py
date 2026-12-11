from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import PipelineConfig


def _scalar(connection: sqlite3.Connection, sql: str, params=()):
    return connection.execute(sql, params).fetchone()[0]


def validate_workspace(
    connection: sqlite3.Connection, config: PipelineConfig
) -> dict:
    tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    checks: list[dict] = []

    def check(name: str, failures: int, detail: str) -> None:
        checks.append({"name": name, "passed": failures == 0, "failures": failures,
                       "detail": detail})

    if "curated_activity" in tables:
        check(
            "activity_threshold",
            _scalar(
                connection,
                "SELECT count(*) FROM curated_activity WHERE pactivity < ?",
                (config.min_pactivity - 1e-9,),
            ),
            "Every retained value has pActivity >= 5 (<=10 µM).",
        )
        check(
            "molar_threshold",
            _scalar(
                connection,
                "SELECT count(*) FROM curated_activity WHERE value_molar IS NOT NULL AND value_molar > ?",
                (config.max_activity_molar + 1e-15,),
            ),
            "Every convertible concentration is <=10 µM.",
        )
        check(
            "single_component_structure",
            _scalar(connection, "SELECT count(*) FROM curated_activity WHERE instr(canonical_smiles,'.') > 0"),
            "No salt/mixture SMILES enter the curated table.",
        )
    if "fragmentations" in tables:
        check(
            "fragment_reconstruction_flag",
            _scalar(connection, "SELECT count(*) FROM fragmentations WHERE reconstruction_ok != 1"),
            "All indexed fragmentations passed reconstruction.",
        )
        check(
            "fragment_size_contract",
            _scalar(
                connection,
                "SELECT count(*) FROM fragmentations WHERE variable_heavy_atoms > ? "
                "OR variable_heavy_atoms >= context_heavy_atoms",
                (config.max_variable_heavy_atoms,),
            ),
            "Variable fragments obey atom-count and smaller-than-context rules.",
        )
        check(
            "fragment_cut_contract",
            _scalar(
                connection,
                "SELECT count(*) FROM fragmentations WHERE cut_count < 1 OR cut_count > ?",
                (config.max_cuts,),
            ),
            "Every fragmentation uses the configured 1–3 cut range.",
        )
        check(
            "fragment_fraction_contract",
            _scalar(
                connection,
                "SELECT count(*) FROM fragmentations WHERE "
                "1.0*variable_heavy_atoms/(variable_heavy_atoms+context_heavy_atoms) >= ?",
                (config.max_variable_fraction,),
            ),
            "Variable-fragment fraction remains below the configured limit.",
        )
    for table in ("assay_pairs", "target_pairs"):
        if table not in tables:
            continue
        check(
            f"{table}_delta_direction",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} WHERE abs(delta_pactivity - "
                "(destination_pactivity-source_pactivity)) > 1e-9",
            ),
            "ΔpActivity is destination minus source.",
        )
        check(
            f"{table}_replacement_label",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} WHERE replacement != "
                "source_fragment || '>>' || destination_fragment",
            ),
            "Replacement labels match their oriented fragments.",
        )
        check(
            f"{table}_distinct_fragments",
            _scalar(connection, f"SELECT count(*) FROM {table} WHERE source_fragment=destination_fragment"),
            "Every pair changes a fragment.",
        )
        check(
            f"{table}_distinct_molecules",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} WHERE source_molecule_id=destination_molecule_id",
            ),
            "Every pair joins two distinct parent molecules.",
        )
        check(
            f"{table}_lexical_orientation",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} WHERE source_fragment >= destination_fragment",
            ),
            "Transformation orientation is deterministic and lexical.",
        )
        check(
            f"{table}_fold_change",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} WHERE abs(fold_change-pow(10.0,delta_pactivity)) "
                "> max(1e-9,1e-9*fold_change)",
            ),
            "Fold change equals 10^ΔpActivity.",
        )
        check(
            f"{table}_activity_class",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} WHERE "
                "(abs(delta_pactivity) <= ? AND activity_class != 'activity-conserving') OR "
                "(delta_pactivity > ? AND activity_class != 'potency-improving') OR "
                "(delta_pactivity < -? AND activity_class != 'potency-reducing')",
                (config.activity_conserving_delta,) * 3,
            ),
            "Activity class agrees with the configured tenfold boundary.",
        )
        if table == "assay_pairs":
            membership = (
                "SELECT count(*) FROM assay_pairs p WHERE NOT EXISTS ("
                "SELECT 1 FROM assay_compound a WHERE a.assay_id=p.assay_id "
                "AND a.target_id=p.target_id AND a.standard_type=p.standard_type "
                "AND a.molecule_id=p.source_molecule_id) OR NOT EXISTS ("
                "SELECT 1 FROM assay_compound a WHERE a.assay_id=p.assay_id "
                "AND a.target_id=p.target_id AND a.standard_type=p.standard_type "
                "AND a.molecule_id=p.destination_molecule_id)"
            )
            tier_failures = _scalar(
                connection,
                "SELECT count(*) FROM assay_pairs WHERE "
                "(source_n_measurements>1 AND destination_n_measurements>1 "
                "AND evidence_tier!='A') OR "
                "((source_n_measurements<=1 OR destination_n_measurements<=1) "
                "AND evidence_tier!='B')",
            )
            unordered_duplicate_sql = (
                "SELECT count(*) FROM (SELECT assay_id,standard_type,"
                "min(source_molecule_id,destination_molecule_id) AS mol_a,"
                "max(source_molecule_id,destination_molecule_id) AS mol_b "
                "FROM assay_pairs GROUP BY assay_id,standard_type,mol_a,mol_b "
                "HAVING count(*)>1)"
            )
        else:
            membership = (
                "SELECT count(*) FROM target_pairs p WHERE NOT EXISTS ("
                "SELECT 1 FROM target_compound t WHERE t.target_id=p.target_id "
                "AND t.target_organism=p.target_organism "
                "AND t.standard_type=p.standard_type "
                "AND t.molecule_id=p.source_molecule_id) OR NOT EXISTS ("
                "SELECT 1 FROM target_compound t WHERE t.target_id=p.target_id "
                "AND t.target_organism=p.target_organism "
                "AND t.standard_type=p.standard_type "
                "AND t.molecule_id=p.destination_molecule_id)"
            )
            tier_failures = _scalar(
                connection,
                "SELECT count(*) FROM target_pairs WHERE "
                "(max(source_pactivity_iqr,destination_pactivity_iqr)>? "
                "AND evidence_tier!='D') OR "
                "(max(source_pactivity_iqr,destination_pactivity_iqr)<=? "
                "AND evidence_tier!='C')",
                (config.target_heterogeneity_iqr_warning,) * 2,
            )
            unordered_duplicate_sql = (
                "SELECT count(*) FROM (SELECT target_id,target_organism,standard_type,"
                "min(source_molecule_id,destination_molecule_id) AS mol_a,"
                "max(source_molecule_id,destination_molecule_id) AS mol_b "
                "FROM target_pairs GROUP BY target_id,target_organism,standard_type,mol_a,mol_b "
                "HAVING count(*)>1)"
            )
        check(
            f"{table}_biological_membership",
            _scalar(connection, membership),
            "Both compounds occur in the exact assay/target, organism and endpoint group.",
        )
        check(
            f"{table}_evidence_tier",
            tier_failures,
            "Evidence tiers agree with replicate counts or target heterogeneity.",
        )
        check(
            f"{table}_unordered_pair_uniqueness",
            _scalar(connection, unordered_duplicate_sql),
            "Alternative MMP orientations resolve to one unordered biological compound pair.",
        )
        check(
            f"{table}_fragment_membership",
            _scalar(
                connection,
                f"SELECT count(*) FROM {table} p WHERE NOT EXISTS ("
                "SELECT 1 FROM fragmentations f WHERE f.molecule_id=p.source_molecule_id "
                "AND f.context_smiles=p.context_smiles AND f.variable_smiles=p.source_fragment "
                "AND f.cut_count=p.cut_count) OR NOT EXISTS ("
                "SELECT 1 FROM fragmentations f WHERE f.molecule_id=p.destination_molecule_id "
                "AND f.context_smiles=p.context_smiles AND f.variable_smiles=p.destination_fragment "
                "AND f.cut_count=p.cut_count)",
            ),
            "Both pair endpoints link to reconstruction-validated fragment records.",
        )
    return {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def write_validation(report: dict, destination: str | Path) -> None:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
