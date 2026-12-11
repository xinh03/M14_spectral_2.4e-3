"""M7 专用的 fail-closed 生命周期与可复现工件工具。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .data import sha256_file


M7_LIFECYCLE_SCHEMA_VERSION = "1.0.0"
M7_ALLOWED_PARTITIONS = frozenset({"inner_train", "inner_calibration", "inner_validation"})
M7_RETIRED_PARTITIONS = frozenset({"test", "old_test", "aggregate_inspected_internal_holdout"})


class M7LifecycleError(RuntimeError):
    """M7 数据或运行生命周期合同被违反。"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def require_m7_partition(partition: str, *, allow_development_challenge: bool = False) -> str:
    normalized = str(partition).strip().lower()
    allowed = set(M7_ALLOWED_PARTITIONS)
    if allow_development_challenge:
        allowed.add("development_challenge")
    if normalized in M7_RETIRED_PARTITIONS or normalized not in allowed:
        raise M7LifecycleError(
            f"M7 拒绝访问 partition={partition!r}；允许值={sorted(allowed)}，旧 test 已永久退休"
        )
    return normalized


def validate_test_incident(path: str | Path) -> dict[str, Any]:
    incident = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "old_test_status": "retired_contaminated_for_m7",
        "pristine_final_test_available": False,
        "impact": "strict_blindness_lost",
    }
    for field, value in expected.items():
        if incident.get(field) != value:
            raise M7LifecycleError(f"test incident 字段不符合冻结合同：{field}={incident.get(field)!r}")
    return incident


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _json_safe(value: Any) -> Any:
    """递归把 NaN/Inf 换成 None，保证严格 JSON 可写。

    训练指标里 per-cluster R² 等字段在 cluster 只有常数标签时会成为 NaN；
    progress.json 不应因此中断训练。
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def atomic_write_json(path: str | Path, value: Mapping[str, Any]) -> Path:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        _json_safe(dict(value)), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ).encode("utf-8") + b"\n"
    descriptor, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    return target


@dataclass(frozen=True)
class M7AccessEvent:
    run_id: str
    path: str
    columns: tuple[str, ...]
    partition: str
    purpose_zh: str

    def as_dict(self) -> dict[str, Any]:
        partition = require_m7_partition(self.partition, allow_development_challenge=True)
        return {
            "schema_version": M7_LIFECYCLE_SCHEMA_VERSION,
            "event": "m7_data_access",
            "utc": utc_now(),
            "run_id": self.run_id,
            "path": str(Path(self.path).resolve()),
            "columns": list(self.columns),
            "partition": partition,
            "purpose_zh": self.purpose_zh,
        }


def write_access_event(event: M7AccessEvent, event_directory: str | Path) -> Path:
    payload = event.as_dict()
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return atomic_write_json(Path(event_directory) / f"{payload['utc'].replace(':', '')}-{digest[:16]}.json", payload)


def source_merkle_manifest(paths: Iterable[str | Path]) -> dict[str, Any]:
    files: list[Path] = []
    for value in paths:
        path = Path(value).resolve()
        if not path.exists():
            raise M7LifecycleError(f"源码工件不存在：{path}")
        files.extend([path] if path.is_file() else [item for item in path.rglob("*") if item.is_file()])
    records = []
    root_digest = hashlib.sha256()
    for path in sorted(set(files), key=str):
        digest = sha256_file(path)
        records.append({"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size})
        root_digest.update(str(path).encode("utf-8") + b"\0" + digest.encode("ascii") + b"\n")
    if not records:
        raise M7LifecycleError("源码 Merkle manifest 不能为空")
    return {
        "schema_version": M7_LIFECYCLE_SCHEMA_VERSION,
        "sha256": root_digest.hexdigest(),
        "file_count": len(records),
        "files": records,
    }


def make_m7_run_id(
    *, utc_compact: str, config_sha256: str, source_sha256: str, data_sha256: str,
    split_sha256: str, weights_sha256: str,
) -> str:
    values = (config_sha256, source_sha256, data_sha256, split_sha256, weights_sha256)
    if any(len(value) < 8 for value in values):
        raise M7LifecycleError("run ID 的所有哈希至少需要 8 个字符")
    return "m7-{}-{}-{}-{}-{}-{}".format(utc_compact, *(value[:8] for value in values))

