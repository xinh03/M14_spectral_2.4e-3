from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


EXPORT_TABLES = (
    "assay_compound",
    "target_compound",
    "fragmentations",
    "assay_pairs",
    "target_pairs",
    "replacement_summary",
)


def export_table_to_parquet(
    connection: sqlite3.Connection,
    table: str,
    destination: Path,
    batch_size: int = 50_000,
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    cursor = connection.execute(f"SELECT * FROM {table}")
    columns = [description[0] for description in cursor.description]
    writer = None
    count = 0
    try:
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            records = [dict(zip(columns, tuple(row), strict=True)) for row in rows]
            arrow_table = pa.Table.from_pylist(records)
            if writer is None:
                writer = pq.ParquetWriter(
                    destination, arrow_table.schema, compression="zstd", use_dictionary=True
                )
            writer.write_table(arrow_table)
            count += len(rows)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        # Preserve a valid Parquet deliverable even when a table has no rows.
        # SQLite type affinity is sufficient here because empty files carry no values.
        declared_types = {
            row[1]: (row[2] or "TEXT").upper()
            for row in connection.execute(f"PRAGMA table_info({table})")
        }
        def arrow_type(column: str) -> pa.DataType:
            declared = declared_types.get(column, "TEXT")
            if "INT" in declared:
                return pa.int64()
            if any(token in declared for token in ("REAL", "FLOA", "DOUB")):
                return pa.float64()
            if "BLOB" in declared:
                return pa.binary()
            return pa.string()

        empty_table = pa.table(
            {column: pa.array([], type=arrow_type(column)) for column in columns}
        )
        pq.write_table(empty_table, destination, compression="zstd")
        destination.with_suffix(".empty.json").write_text(
            json.dumps({"table": table, "rows": 0, "columns": columns}, indent=2) + "\n"
        )
    return count


def export_preview_csv(
    connection: sqlite3.Connection, table: str, destination: Path, limit: int = 1000
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    cursor = connection.execute(f"SELECT * FROM {table} LIMIT ?", (limit,))
    columns = [description[0] for description in cursor.description]
    rows = cursor.fetchall()
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(tuple(row) for row in rows)
    return len(rows)


def export_all(
    connection: sqlite3.Connection,
    output_dir: str | Path,
    *,
    batch_size: int = 50_000,
) -> dict[str, int]:
    output = Path(output_dir)
    counts: dict[str, int] = {}
    existing = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    for table in EXPORT_TABLES:
        if table not in existing:
            continue
        counts[table] = export_table_to_parquet(
            connection, table, output / f"{table}.parquet", batch_size
        )
        if table in {"assay_pairs", "target_pairs", "replacement_summary"}:
            export_preview_csv(connection, table, output / "preview" / f"{table}.csv")
    (output / "export_counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return counts
