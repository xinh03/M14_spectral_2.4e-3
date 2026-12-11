from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .workspace import set_metric


def build_replacement_summary(connection: sqlite3.Connection) -> int:
    connection.executescript(
        """
        DROP TABLE IF EXISTS replacement_summary;
        CREATE TABLE replacement_summary AS
        WITH all_pairs AS (
            SELECT 'assay' AS layer, replacement, activity_class, evidence_tier,
                   delta_pactivity, target_id, assay_id
            FROM assay_pairs
            UNION ALL
            SELECT 'target' AS layer, replacement, activity_class, evidence_tier,
                   delta_pactivity, target_id, NULL AS assay_id
            FROM target_pairs
        )
        SELECT layer, replacement, activity_class, evidence_tier,
               COUNT(*) AS occurrence_count,
               COUNT(DISTINCT target_id) AS target_count,
               COUNT(DISTINCT assay_id) AS assay_count,
               AVG(delta_pactivity) AS mean_delta_pactivity,
               MIN(delta_pactivity) AS min_delta_pactivity,
               MAX(delta_pactivity) AS max_delta_pactivity
        FROM all_pairs
        GROUP BY layer,replacement,activity_class,evidence_tier;
        CREATE INDEX idx_replacement_summary_count
          ON replacement_summary(occurrence_count DESC);
        """
    )
    count = connection.execute("SELECT count(*) FROM replacement_summary").fetchone()[0]
    set_metric(connection, "summarize", "replacement_rows", count)
    connection.commit()
    return count


def collect_results(connection: sqlite3.Connection) -> dict:
    tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    counts = {}
    for table in (
        "curated_activity", "assay_compound", "target_compound", "fragmentations",
        "assay_pairs", "target_pairs", "replacement_summary",
    ):
        if table in tables:
            counts[table] = connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    metrics = [dict(row) for row in connection.execute(
        "SELECT stage,metric,value,recorded_at FROM stage_metrics ORDER BY stage,metric"
    )]
    rejections = [dict(row) for row in connection.execute(
        "SELECT stage,reason,count FROM rejection_counts ORDER BY stage,reason"
    )]
    distributions = {}
    for table in ("assay_pairs", "target_pairs"):
        if table in tables:
            distributions[table] = {
                "activity_class": [dict(row) for row in connection.execute(
                    f"SELECT activity_class,count(*) AS count FROM {table} GROUP BY activity_class"
                )],
                "evidence_tier": [dict(row) for row in connection.execute(
                    f"SELECT evidence_tier,count(*) AS count FROM {table} GROUP BY evidence_tier"
                )],
                "cut_count": [dict(row) for row in connection.execute(
                    f"SELECT cut_count,count(*) AS count FROM {table} GROUP BY cut_count"
                )],
            }
    return {
        "counts": counts,
        "stage_metrics": metrics,
        "rejections": rejections,
        "distributions": distributions,
    }


def write_results(connection: sqlite3.Connection, destination: str | Path) -> dict:
    result = collect_results(connection)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result

