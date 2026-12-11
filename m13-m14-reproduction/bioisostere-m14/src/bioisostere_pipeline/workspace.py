from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def connect_workspace(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA temp_store=FILE")
    initialize_workspace(connection)
    return connection


def initialize_workspace(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS stage_metrics (
            stage TEXT NOT NULL,
            metric TEXT NOT NULL,
            value REAL NOT NULL,
            recorded_at TEXT NOT NULL,
            PRIMARY KEY(stage, metric)
        );
        CREATE TABLE IF NOT EXISTS rejection_counts (
            stage TEXT NOT NULL,
            reason TEXT NOT NULL,
            count INTEGER NOT NULL,
            PRIMARY KEY(stage, reason)
        );
        """
    )
    connection.commit()


def set_metadata(connection: sqlite3.Connection, key: str, value: Any) -> None:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    connection.execute(
        "INSERT INTO metadata(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, serialized),
    )


def set_metric(connection: sqlite3.Connection, stage: str, metric: str, value: float) -> None:
    now = datetime.now(timezone.utc).isoformat()
    connection.execute(
        "INSERT INTO stage_metrics(stage,metric,value,recorded_at) VALUES(?,?,?,?) "
        "ON CONFLICT(stage,metric) DO UPDATE SET value=excluded.value,recorded_at=excluded.recorded_at",
        (stage, metric, float(value), now),
    )


def add_rejections(
    connection: sqlite3.Connection, stage: str, counts: dict[str, int]
) -> None:
    connection.executemany(
        "INSERT INTO rejection_counts(stage,reason,count) VALUES(?,?,?) "
        "ON CONFLICT(stage,reason) DO UPDATE SET count=excluded.count",
        ((stage, reason, count) for reason, count in sorted(counts.items())),
    )

