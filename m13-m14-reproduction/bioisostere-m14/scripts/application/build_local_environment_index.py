#!/usr/bin/env python3
"""Build the statistically supported local-environment subset.

The source workspace stays immutable.  Only replacement/context groups with at
least ``--min-pairs`` same-assay pairs enter this secondary evidence index.
Global statistics remain in the original workspace/service index and are never
overwritten by this build.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
from pathlib import Path

from bioisostere_pipeline.application.chemistry import (
    LOCAL_ENVIRONMENT_METHOD_VERSION,
    local_environment,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=PROJECT_ROOT / "data/interim/bioisostere_workspace.sqlite",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/processed/application/local_environment_stats.sqlite",
    )
    parser.add_argument("--min-pairs", type=int, default=5)
    return parser.parse_args()


def create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE context_stats(
          replacement TEXT NOT NULL,
          context_smiles TEXT NOT NULL,
          signature_r0 TEXT NOT NULL,
          signature_r1 TEXT NOT NULL,
          signature_r2 TEXT NOT NULL,
          pseudosmiles_r2 TEXT NOT NULL,
          pair_count INTEGER NOT NULL,
          assay_count INTEGER NOT NULL,
          target_count INTEGER NOT NULL,
          sum_delta_pactivity REAL NOT NULL,
          min_delta_pactivity REAL NOT NULL,
          max_delta_pactivity REAL NOT NULL,
          improving_count INTEGER NOT NULL,
          reducing_count INTEGER NOT NULL,
          conserving_count INTEGER NOT NULL,
          strong_decrease_count INTEGER NOT NULL,
          moderate_decrease_count INTEGER NOT NULL,
          conserved_count INTEGER NOT NULL,
          moderate_increase_count INTEGER NOT NULL,
          strong_increase_count INTEGER NOT NULL,
          tier_a_count INTEGER NOT NULL,
          PRIMARY KEY(replacement,context_smiles)
        ) WITHOUT ROWID;
        CREATE TABLE environment_stats(
          replacement TEXT NOT NULL,
          radius INTEGER NOT NULL,
          signature TEXT NOT NULL,
          context_count INTEGER NOT NULL,
          pair_count INTEGER NOT NULL,
          assay_count_sum INTEGER NOT NULL,
          target_count_sum INTEGER NOT NULL,
          sum_delta_pactivity REAL NOT NULL,
          min_delta_pactivity REAL NOT NULL,
          max_delta_pactivity REAL NOT NULL,
          improving_count INTEGER NOT NULL,
          reducing_count INTEGER NOT NULL,
          conserving_count INTEGER NOT NULL,
          strong_decrease_count INTEGER NOT NULL,
          moderate_decrease_count INTEGER NOT NULL,
          conserved_count INTEGER NOT NULL,
          moderate_increase_count INTEGER NOT NULL,
          strong_increase_count INTEGER NOT NULL,
          tier_a_count INTEGER NOT NULL,
          PRIMARY KEY(replacement,radius,signature)
        ) WITHOUT ROWID;
        """
    )


def build(workspace: Path, output: Path, min_pairs: int) -> None:
    if min_pairs < 2:
        raise ValueError("局部环境统计子集的 min-pairs 必须至少为 2")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".building")
    if temporary.exists():
        temporary.unlink()
    source = sqlite3.connect(f"file:{workspace}?mode=ro", uri=True, timeout=60)
    source.row_factory = sqlite3.Row
    source.execute("PRAGMA query_only=ON")
    source.execute("PRAGMA temp_store=MEMORY")
    destination = sqlite3.connect(temporary)
    create_schema(destination)
    started = time.time()
    sql = """
        SELECT replacement,context_smiles,COUNT(*) AS pair_count,
               COUNT(DISTINCT assay_id) AS assay_count,
               COUNT(DISTINCT target_id) AS target_count,
               SUM(delta_pactivity) AS sum_delta_pactivity,
               MIN(delta_pactivity) AS min_delta_pactivity,
               MAX(delta_pactivity) AS max_delta_pactivity,
               SUM(delta_pactivity>=0.5) AS improving_count,
               SUM(delta_pactivity<=-0.5) AS reducing_count,
               SUM(ABS(delta_pactivity)<=0.3) AS conserving_count,
               SUM(delta_pactivity < -1.0) AS strong_decrease_count,
               SUM(delta_pactivity >= -1.0 AND delta_pactivity < -0.3) AS moderate_decrease_count,
               SUM(delta_pactivity >= -0.3 AND delta_pactivity <= 0.3) AS conserved_count,
               SUM(delta_pactivity > 0.3 AND delta_pactivity <= 1.0) AS moderate_increase_count,
               SUM(delta_pactivity > 1.0) AS strong_increase_count,
               SUM(evidence_tier='A') AS tier_a_count
        FROM assay_pairs
        GROUP BY replacement,context_smiles
        HAVING COUNT(*)>=?
        ORDER BY replacement,context_smiles
    """
    insert_sql = "INSERT INTO context_stats VALUES(" + ",".join("?" for _ in range(21)) + ")"
    batch: list[tuple] = []
    processed = 0
    skipped = 0
    for row in source.execute(sql, (min_pairs,)):
        try:
            environment = local_environment(row["context_smiles"], max_radius=2)
        except ValueError:
            skipped += 1
            continue
        batch.append(
            (
                row["replacement"], row["context_smiles"],
                environment["radii"]["0"]["signature"],
                environment["radii"]["1"]["signature"],
                environment["radii"]["2"]["signature"],
                environment["radii"]["2"]["pseudosmiles"],
                row["pair_count"], row["assay_count"], row["target_count"],
                row["sum_delta_pactivity"], row["min_delta_pactivity"],
                row["max_delta_pactivity"], row["improving_count"],
                row["reducing_count"], row["conserving_count"],
                row["strong_decrease_count"], row["moderate_decrease_count"],
                row["conserved_count"], row["moderate_increase_count"],
                row["strong_increase_count"], row["tier_a_count"],
            )
        )
        if len(batch) >= 1000:
            destination.executemany(insert_sql, batch)
            destination.commit()
            processed += len(batch)
            batch.clear()
            if processed % 25000 == 0:
                print(f"已写入 {processed:,} 个环境组（{time.time()-started:.1f}s）", flush=True)
    if batch:
        destination.executemany(insert_sql, batch)
        processed += len(batch)
        destination.commit()

    for radius in range(3):
        destination.execute(
            f"""
            INSERT INTO environment_stats
            SELECT replacement,{radius},signature_r{radius},COUNT(*),SUM(pair_count),
                   SUM(assay_count),SUM(target_count),SUM(sum_delta_pactivity),
                   MIN(min_delta_pactivity),MAX(max_delta_pactivity),
                   SUM(improving_count),SUM(reducing_count),SUM(conserving_count),
                   SUM(strong_decrease_count),SUM(moderate_decrease_count),
                   SUM(conserved_count),SUM(moderate_increase_count),
                   SUM(strong_increase_count),
                   SUM(tier_a_count)
            FROM context_stats
            GROUP BY replacement,signature_r{radius}
            """
        )
    destination.executescript(
        """
        CREATE INDEX idx_context_signature_r2
          ON context_stats(replacement,signature_r2,pair_count DESC);
        CREATE INDEX idx_context_signature_r1
          ON context_stats(replacement,signature_r1,pair_count DESC);
        ANALYZE;
        """
    )
    source_pair_count = source.execute("SELECT COUNT(*) FROM assay_pairs").fetchone()[0]
    subset_pair_count = destination.execute(
        "SELECT COALESCE(SUM(pair_count),0) FROM context_stats"
    ).fetchone()[0]
    metadata = {
        "build_status": "complete",
        "method_version": LOCAL_ENVIRONMENT_METHOD_VERSION,
        "minimum_pairs_per_exact_context": str(min_pairs),
        "source_pair_count": str(source_pair_count),
        "context_group_count": str(processed),
        "subset_pair_count": str(subset_pair_count),
        "source_pair_coverage": f"{subset_pair_count/source_pair_count:.12f}",
        "skipped_invalid_context_count": str(skipped),
        "display_policy": "local-primary-when-supported-global-always-visible",
        "activity_classification": "m13-five-class-v1:-1,-0.3,0.3,1",
    }
    destination.executemany("INSERT INTO metadata VALUES(?,?)", metadata.items())
    destination.commit()
    destination.close()
    source.close()
    os.replace(temporary, output)
    print(
        f"完成：{processed:,} 环境组，覆盖 {subset_pair_count:,}/{source_pair_count:,} pair，"
        f"耗时 {time.time()-started:.1f}s；输出 {output}",
        flush=True,
    )


if __name__ == "__main__":
    options = arguments()
    build(options.workspace.resolve(), options.output.resolve(), options.min_pairs)
