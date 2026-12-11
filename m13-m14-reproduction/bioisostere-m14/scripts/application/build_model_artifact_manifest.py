#!/usr/bin/env python3
"""为最终模型研究交付生成显式文件 SHA256 清单。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="生成模型研究交付 artifact SHA256 manifest")
    parser.add_argument("--artifact", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifacts = []
    seen: set[str] = set()
    for supplied in args.artifact:
        path = supplied.resolve()
        if not path.is_file():
            raise RuntimeError(f"artifact 不存在或不是文件：{path}")
        key = str(path)
        if key in seen:
            raise RuntimeError(f"artifact 重复：{path}")
        seen.add(key)
        artifacts.append(
            {"path": key, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    manifest = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_count": len(artifacts),
        "artifacts": sorted(artifacts, key=lambda item: item["path"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
