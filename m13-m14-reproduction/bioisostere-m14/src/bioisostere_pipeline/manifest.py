from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_raw_manifest(raw_dir: str | Path) -> dict:
    raw = Path(raw_dir)
    archive = raw / "chembl_37_sqlite.tar.gz"
    database = raw / "chembl_37.db"
    official_sha = None
    for line in (raw / "checksums.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] == archive.name:
            official_sha = fields[0]
            break
    archive_sha = sha256_file(archive)
    if official_sha is None or archive_sha != official_sha:
        raise ValueError("archive SHA-256 does not match the official checksum")
    return {
        "dataset": "ChEMBL",
        "release": 37,
        "official_url": "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_sqlite.tar.gz",
        "retrieved_and_verified_at": datetime.now(timezone.utc).isoformat(),
        "license_files": ["LICENSE", "REQUIRED.ATTRIBUTION"],
        "archive": {
            "path": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": archive_sha,
            "official_sha256": official_sha,
        },
        "database": {"path": str(database), "bytes": database.stat().st_size},
    }


def write_manifest(manifest: dict, destination: str | Path) -> None:
    path = Path(destination)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

