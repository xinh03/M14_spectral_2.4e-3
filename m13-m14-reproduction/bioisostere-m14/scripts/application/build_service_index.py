#!/usr/bin/env python3
"""Build the immutable, indexed lookup database used by the web application."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from bioisostere_pipeline.application.settings import ServiceSettings, load_safety_config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_target(target_id: str, name: str, safety: dict) -> tuple[str | None, str | None]:
    lower_name = name.lower()
    for group in safety["groups"]:
        if target_id in group["target_ids"] or any(
            pattern.lower() in lower_name for pattern in group["name_patterns"]
        ):
            return group["id"], group["label_zh"]
    return None, None


def build(settings: ServiceSettings, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".building")
    if temporary.exists():
        temporary.unlink()
    started = time.perf_counter()
    connection = sqlite3.connect(temporary)
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            INSERT INTO metadata VALUES('build_status','building');
            """
        )
        connection.execute(
            "ATTACH DATABASE ? AS source",
            (f"file:{settings.workspace_database}?mode=ro",),
        )
        connection.executescript(
            """
            CREATE TEMP TABLE tier_a_support AS
            SELECT replacement,COUNT(*) AS tier_a_count
            FROM source.assay_pairs
            WHERE evidence_tier='A'
            GROUP BY replacement;
            CREATE INDEX temp.idx_tier_a_replacement ON tier_a_support(replacement);

            CREATE TABLE replacement_support AS
            SELECT s.replacement,s.pair_count,s.assay_count,s.target_count,
                   s.context_count,s.activity_conserving_count,
                   s.potency_improving_count,s.potency_reducing_count,
                   s.activity_conserving_fraction,s.mean_abs_delta_pactivity,
                   CAST(e.replacement IS NOT NULL AS INTEGER) AS external_rule_match,
                   COALESCE(e.source_name,'') AS external_rule_source,
                   COALESCE(e.source_rule_count,0) AS external_rule_count,
                   COALESCE(a.tier_a_count,0) AS tier_a_count,
                   substr(s.replacement,1,instr(s.replacement,'>>')-1) AS source_fragment,
                   substr(s.replacement,instr(s.replacement,'>>')+2) AS destination_fragment
            FROM source.assay_replacement_support s
            LEFT JOIN source.external_bioisostere_rule_variants e USING(replacement)
            LEFT JOIN tier_a_support a USING(replacement);
            CREATE UNIQUE INDEX idx_support_replacement ON replacement_support(replacement);
            CREATE INDEX idx_support_public
              ON replacement_support(target_count,assay_count,context_count,pair_count);
            CREATE INDEX idx_support_source ON replacement_support(source_fragment);
            CREATE INDEX idx_support_destination ON replacement_support(destination_fragment);

            CREATE TABLE target_catalog(
              target_chembl_id TEXT PRIMARY KEY,
              target_name TEXT NOT NULL,
              target_type TEXT,
              target_organism TEXT,
              safety_group TEXT,
              safety_label_zh TEXT
            );
            CREATE TABLE target_class(
              target_chembl_id TEXT NOT NULL,
              protein_class_id INTEGER NOT NULL,
              class_level INTEGER,
              class_name TEXT NOT NULL,
              class_short_name TEXT,
              PRIMARY KEY(target_chembl_id,protein_class_id)
            );
            """
        )
        safety = load_safety_config()
        target_rows = connection.execute(
            """
            SELECT DISTINCT target_chembl_id,target_name,target_type,target_organism
            FROM source.target_compound
            ORDER BY target_chembl_id
            """
        )
        payload = []
        for row in target_rows:
            group, label = classify_target(row["target_chembl_id"], row["target_name"], safety)
            payload.append((*tuple(row), group, label))
        connection.executemany(
            "INSERT INTO target_catalog VALUES(?,?,?,?,?,?)", payload
        )
        if settings.raw_database and settings.raw_database.exists():
            connection.execute(
                "ATTACH DATABASE ? AS chembl",
                (f"file:{settings.raw_database}?mode=ro",),
            )
            class_cursor = connection.execute(
                """
                INSERT OR IGNORE INTO target_class
                SELECT td.chembl_id,pc.protein_class_id,pc.class_level,
                       pc.pref_name,pc.short_name
                FROM chembl.target_dictionary td
                JOIN chembl.target_components tc ON tc.tid=td.tid
                JOIN chembl.component_class cc ON cc.component_id=tc.component_id
                JOIN chembl.protein_classification pc
                  ON pc.protein_class_id=cc.protein_class_id
                JOIN target_catalog catalog ON catalog.target_chembl_id=td.chembl_id
                WHERE pc.pref_name IS NOT NULL
                """
            )
            class_cursor.close()
            connection.commit()
            connection.execute("DETACH DATABASE chembl")
        connection.executescript(
            """
            CREATE INDEX idx_target_name ON target_catalog(target_name);
            CREATE INDEX idx_target_safety ON target_catalog(safety_group);
            CREATE INDEX idx_target_class_id ON target_class(protein_class_id,target_chembl_id);
            CREATE INDEX idx_target_class_name ON target_class(class_name);
            """
        )
        counts = {
            "replacement_support": connection.execute(
                "SELECT COUNT(*) FROM replacement_support"
            ).fetchone()[0],
            "public_replacements": connection.execute(
                """
                SELECT COUNT(*) FROM replacement_support
                WHERE pair_count>=? AND assay_count>=? AND target_count>=? AND context_count>=?
                """,
                (
                    settings.public_pair_count,
                    settings.public_assay_count,
                    settings.public_target_count,
                    settings.public_context_count,
                ),
            ).fetchone()[0],
            "targets": connection.execute("SELECT COUNT(*) FROM target_catalog").fetchone()[0],
            "safety_targets": connection.execute(
                "SELECT COUNT(*) FROM target_catalog WHERE safety_group IS NOT NULL"
            ).fetchone()[0],
            "target_class_links": connection.execute(
                "SELECT COUNT(*) FROM target_class"
            ).fetchone()[0],
        }
        metadata = {
            "build_status": "complete",
            "schema_version": settings.schema_version,
            "data_version": settings.data_version,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "source_path": str(settings.workspace_database),
            "source_size": str(settings.workspace_database.stat().st_size),
            "counts": json.dumps(counts, sort_keys=True),
        }
        connection.executemany(
            "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)", metadata.items()
        )
        connection.execute("DETACH DATABASE source")
        connection.execute("PRAGMA optimize")
        connection.commit()
    finally:
        connection.close()
    os.replace(temporary, destination)
    report = {
        "passed": True,
        "destination": str(destination),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256(destination),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "counts": counts,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/application/service.json")
    parser.add_argument("--output")
    parser.add_argument("--report", default="results/application/service_index_build.json")
    args = parser.parse_args()
    settings = ServiceSettings.load(args.config)
    output = Path(args.output) if args.output else settings.service_index
    report = build(settings, output)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
