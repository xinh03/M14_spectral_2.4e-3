"""模型候选冻结与测试集一次性访问的可审计状态机。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .data import sha256_file


LIFECYCLE_SCHEMA_VERSION = "1.0.0"
_IGNORED_SOURCE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache"}
PROJECT_TRUST_ROOT = Path(__file__).resolve().parents[3]
REQUIRED_INDEPENDENT_AUDIT_CHECK_IDS = frozenset(
    {
        "dataset_frozen_hash",
        "group_assignment_frozen_hash",
        "group_assignment_is_function",
        "sequence_cluster_mapping_contract",
        "row_partition_union",
        "row_partition_exclusivity",
        "entity_zero_overlap",
        "reverse_replacement_colocation",
        "group_row_count_recomputation",
        "cache_upstream_hash_contract",
        "cache_partition_row_contract",
        "cache_shard_files_and_rows",
        "cache_manifest_contract_hash",
    }
)


class ModelLifecycleError(RuntimeError):
    """模型生命周期门禁失败。"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ModelLifecycleError(f"内容不能被规范化为 JSON：{exc}") from exc


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _read_json(path: str | Path, description: str) -> dict[str, Any]:
    target = Path(path).resolve()
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelLifecycleError(f"{description}不存在：{target}") from exc
    except json.JSONDecodeError as exc:
        raise ModelLifecycleError(f"{description}不是合法 JSON：{target}（{exc}）") from exc
    if not isinstance(value, dict):
        raise ModelLifecycleError(f"{description}顶层必须是 JSON 对象：{target}")
    return value


def _artifact(path: str | Path, description: str) -> dict[str, Any]:
    target = Path(path).resolve()
    if not target.is_file():
        raise ModelLifecycleError(f"{description}不存在或不是文件：{target}")
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "size_bytes": target.stat().st_size,
    }


def _atomic_create_json(path: str | Path, value: Mapping[str, Any]) -> Path:
    """通过同文件系统硬链接进行不可覆盖、原子发布。"""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ).encode("utf-8") + b"\n"
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        temporary = Path(name)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise ModelLifecycleError(f"目标已存在，拒绝覆盖不可变文件：{target}") from exc
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256_source_tree(roots: Iterable[str | Path]) -> dict[str, Any]:
    """计算源代码树的路径敏感、内容敏感哈希。"""
    normalized = sorted({Path(root).resolve() for root in roots}, key=str)
    if not normalized:
        raise ModelLifecycleError("至少需要一个 source tree 根目录或文件")
    files: list[tuple[str, Path]] = []
    for root_index, root in enumerate(normalized):
        if not root.exists():
            raise ModelLifecycleError(f"source tree 路径不存在：{root}")
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for candidate in candidates:
            if not candidate.is_file():
                continue
            relative = candidate.name if root.is_file() else candidate.relative_to(root).as_posix()
            if any(part in _IGNORED_SOURCE_PARTS for part in candidate.parts):
                continue
            if candidate.suffix in {".pyc", ".pyo"}:
                continue
            files.append((f"root-{root_index}/{relative}", candidate))
    if not files:
        raise ModelLifecycleError("source tree 中没有可哈希文件")
    digest = hashlib.sha256()
    file_hashes: list[dict[str, Any]] = []
    for relative, path in sorted(files):
        file_hash = sha256_file(path)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
        file_hashes.append({"relative_path": relative, "sha256": file_hash})
    return {
        "roots": [str(path) for path in normalized],
        "sha256": digest.hexdigest(),
        "file_count": len(file_hashes),
        "files": file_hashes,
    }


def _load_checkpoint_metadata(path: Path) -> dict[str, Any]:
    try:
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # torch 会包装多种反序列化异常
        raise ModelLifecycleError(f"无法读取 checkpoint 元数据：{path}（{exc}）") from exc
    if not isinstance(checkpoint, dict):
        raise ModelLifecycleError("checkpoint 顶层必须是字典")
    return checkpoint


def _validate_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    if not metrics:
        raise ModelLifecycleError("冻结候选必须包含非空验证集指标")

    def walk(value: Any, field: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                walk(item, f"{field}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{field}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ModelLifecycleError(f"验证指标含非有限数值：{field}")

    copied = json.loads(_canonical_bytes(dict(metrics)).decode("utf-8"))
    walk(copied, "validation_metrics")
    return copied


def _audit_reference(audit: Mapping[str, Any], field: str) -> tuple[str, str | None]:
    reference = audit.get(field)
    if not isinstance(reference, Mapping):
        artifacts = audit.get("artifacts")
        if isinstance(artifacts, Mapping):
            reference = artifacts.get(field)
    if not isinstance(reference, Mapping) and field == "split_manifest":
        reference = audit.get("split")
    if not isinstance(reference, Mapping) and field == "feature_cache_manifest":
        reference = audit.get("cache")
    if isinstance(reference, Mapping):
        path = reference.get("manifest_path") or reference.get("path")
        digest = reference.get("sha256") or reference.get("manifest_sha256")
    elif isinstance(reference, str):
        path, digest = reference, audit.get(f"{field}_sha256")
    else:
        path = audit.get(f"{field}_path")
        digest = audit.get(f"{field}_sha256")
    if not isinstance(path, str):
        raise ModelLifecycleError(f"独立审计证明缺少 {field} 的 path/manifest_path")
    if digest is not None and not isinstance(digest, str):
        raise ModelLifecycleError(f"独立审计证明中的 {field} 哈希类型非法")
    return str(Path(path).resolve()), digest


def _validate_independent_audit(
    audit: Mapping[str, Any],
    *,
    dataset_artifact: Mapping[str, Any],
    split_artifact: Mapping[str, Any],
    cache_artifact: Mapping[str, Any],
    cache_contract_sha256: str,
) -> None:
    if audit.get("schema_version") != "1.0.0":
        raise ModelLifecycleError("独立审计证明 schema_version 必须为 1.0.0")
    if audit.get("status") != "passed":
        raise ModelLifecycleError("独立审计证明 status 必须为 passed")
    failed_ids = audit.get("failed_check_ids", [])
    if failed_ids:
        raise ModelLifecycleError("独立审计证明含非空 failed_check_ids")
    checks = audit.get("checks")
    if not isinstance(checks, list):
        raise ModelLifecycleError("独立审计证明缺少 checks 列表")
    check_ids = [
        check.get("id") if isinstance(check, Mapping) else None for check in checks
    ]
    if (
        len(check_ids) != len(REQUIRED_INDEPENDENT_AUDIT_CHECK_IDS)
        or len(set(check_ids)) != len(check_ids)
        or set(check_ids) != REQUIRED_INDEPENDENT_AUDIT_CHECK_IDS
    ):
        missing = sorted(REQUIRED_INDEPENDENT_AUDIT_CHECK_IDS.difference(check_ids))
        extra = sorted(
            str(value)
            for value in set(check_ids).difference(REQUIRED_INDEPENDENT_AUDIT_CHECK_IDS)
        )
        raise ModelLifecycleError(
            "独立审计证明必须恰好包含 13 个规定检查项且不得重复；"
            f"missing={missing}, extra={extra}"
        )
    if any(
        not isinstance(check, Mapping) or check.get("status") != "passed" for check in checks
    ):
        raise ModelLifecycleError("独立审计证明包含未通过的检查项")
    if any(not str(check.get("evidence_zh", "")).strip() for check in checks):
        raise ModelLifecycleError("独立审计证明每个规定检查项都必须包含非空 evidence_zh")
    if not str(audit.get("independence_statement_zh", "")).strip():
        raise ModelLifecycleError("独立审计证明缺少 independence_statement_zh")
    expected = {
        "dataset": dataset_artifact,
        "split_manifest": split_artifact,
        "feature_cache_manifest": cache_artifact,
    }
    for field, artifact in expected.items():
        path, digest = _audit_reference(audit, field)
        if path != artifact["path"]:
            raise ModelLifecycleError(f"独立审计证明与冻结资产不一致：{field}")
        if digest is not None and digest != artifact["sha256"]:
            raise ModelLifecycleError(f"独立审计证明与冻结资产不一致：{field}")
        if digest is None and field != "feature_cache_manifest":
            raise ModelLifecycleError(f"独立审计证明缺少冻结资产哈希：{field}")
    _, cache_digest = _audit_reference(audit, "feature_cache_manifest")
    if cache_digest is None:
        contract_checks = [
            check
            for check in (checks or [])
            if isinstance(check, Mapping) and check.get("id") == "cache_manifest_contract_hash"
        ]
        if len(contract_checks) != 1:
            raise ModelLifecycleError(
                "独立审计 cache 未声明 manifest_sha256，且缺少唯一 cache contract 哈希检查"
            )
        contract = contract_checks[0]
        if (
            contract.get("status") != "passed"
            or contract.get("observed") != cache_contract_sha256
            or contract.get("recomputed") != cache_contract_sha256
        ):
            raise ModelLifecycleError("独立审计 cache contract 哈希与冻结缓存不一致")


def derive_canonical_lifecycle_root(
    *,
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    split_manifest_path: str | Path,
    feature_cache_manifest_path: str | Path,
    config_path: str | Path,
    source_roots: Iterable[str | Path],
) -> tuple[Path, Path]:
    """由安装代码位置锚定唯一项目信任根，拒绝调用者改变账本根。"""
    paths = [
        Path(checkpoint_path).resolve(),
        Path(dataset_path).resolve(),
        Path(split_manifest_path).resolve(),
        Path(feature_cache_manifest_path).resolve(),
        Path(config_path).resolve(),
        *(Path(root).resolve() for root in source_roots),
    ]
    project_root = PROJECT_TRUST_ROOT.resolve()
    outside = [str(path) for path in paths if not _path_is_within(path, project_root)]
    if outside:
        raise ModelLifecycleError(
            "冻结资产或源码不在安装代码锚定的项目信任根内：" + json.dumps(outside)
        )
    return project_root, project_root / "results/application/modeling/lifecycle"


def _canonical_access_paths(
    lifecycle_root: str | Path, dataset_sha256: str, split_id: str
) -> tuple[Path, Path, str]:
    root = Path(lifecycle_root).resolve()
    access_key = hashlib.sha256(
        f"{dataset_sha256}\0{split_id}".encode("utf-8")
    ).hexdigest()
    return (
        root / "candidate_registry.jsonl",
        root / "test_ledgers" / f"{access_key}.jsonl",
        access_key,
    )


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def freeze_model_candidate(
    *,
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    split_manifest_path: str | Path,
    feature_cache_manifest_path: str | Path,
    config_path: str | Path,
    independent_audit_path: str | Path,
    source_roots: Iterable[str | Path],
    output_path: str | Path,
    candidate_reason_zh: str,
    lifecycle_root: str | Path | None = None,
    validation_metrics: Mapping[str, Any] | None = None,
    test_access_ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    """冻结唯一候选；输出文件存在时绝不覆盖。"""
    reason = candidate_reason_zh.strip()
    if not reason:
        raise ModelLifecycleError("必须说明候选冻结理由")
    source_root_paths = tuple(Path(root).resolve() for root in source_roots)
    checkpoint_artifact = _artifact(checkpoint_path, "checkpoint")
    dataset_artifact = _artifact(dataset_path, "建模数据")
    split_artifact = _artifact(split_manifest_path, "split manifest")
    cache_artifact = _artifact(feature_cache_manifest_path, "feature cache manifest")
    config_artifact = _artifact(config_path, "训练配置")
    audit_artifact = _artifact(independent_audit_path, "独立审计证明")
    split = _read_json(split_manifest_path, "split manifest")
    cache = _read_json(feature_cache_manifest_path, "feature cache manifest")
    audit = _read_json(independent_audit_path, "独立审计证明")
    checkpoint = _load_checkpoint_metadata(Path(checkpoint_artifact["path"]))

    if split.get("status") != "passed":
        raise ModelLifecycleError("仅允许冻结通过全部门禁的 split manifest")
    if not split.get("leakage_audit", {}).get("entity_zero_overlap"):
        raise ModelLifecycleError("split manifest 缺少 entity_zero_overlap=true")
    if split.get("input_sha256") != dataset_artifact["sha256"]:
        raise ModelLifecycleError("建模数据 SHA-256 与 split manifest 不一致")
    if cache.get("dataset_sha256") != dataset_artifact["sha256"]:
        raise ModelLifecycleError("feature cache 与建模数据 SHA-256 不一致")
    if cache.get("split_manifest_sha256") != split_artifact["sha256"]:
        raise ModelLifecycleError("feature cache 与 split manifest SHA-256 不一致")
    cache_contract = cache.get("cache_contract_sha256")
    if not isinstance(cache_contract, str) or len(cache_contract) != 64:
        raise ModelLifecycleError("feature cache manifest 缺少合法 cache_contract_sha256")
    _validate_independent_audit(
        audit,
        dataset_artifact=dataset_artifact,
        split_artifact=split_artifact,
        cache_artifact=cache_artifact,
        cache_contract_sha256=cache_contract,
    )

    compatibility = checkpoint.get("compatibility_hashes")
    if not isinstance(compatibility, Mapping):
        raise ModelLifecycleError("checkpoint 缺少 compatibility_hashes")
    expected = {
        "dataset": dataset_artifact["sha256"],
        "split_manifest": split_artifact["sha256"],
        "feature_cache": cache_contract,
        "config": config_artifact["sha256"],
    }
    for field, value in expected.items():
        if compatibility.get(field) != value:
            raise ModelLifecycleError(f"checkpoint compatibility_hashes.{field} 不一致")

    checkpoint_metrics = checkpoint.get("validation_metrics")
    selected_metrics = validation_metrics if validation_metrics is not None else checkpoint_metrics
    if validation_metrics is not None and checkpoint_metrics is not None:
        if _canonical_bytes(validation_metrics) != _canonical_bytes(checkpoint_metrics):
            raise ModelLifecycleError("外部验证指标与 checkpoint validation_metrics 不一致")
    metrics = _validate_metrics(selected_metrics or {})
    source_tree = sha256_source_tree(source_root_paths)
    common_root, derived_root = derive_canonical_lifecycle_root(
        checkpoint_path=checkpoint_artifact["path"],
        dataset_path=dataset_artifact["path"],
        split_manifest_path=split_artifact["path"],
        feature_cache_manifest_path=cache_artifact["path"],
        config_path=config_artifact["path"],
        source_roots=source_root_paths,
    )
    if lifecycle_root is not None and Path(lifecycle_root).resolve() != derived_root:
        raise ModelLifecycleError(
            "调用者声明的 lifecycle_root 与冻结资产确定性派生结果不一致"
        )
    root = derived_root
    output = Path(output_path).resolve()
    if not _path_is_within(output, root):
        raise ModelLifecycleError("冻结候选输出必须位于显式 lifecycle_root 内")
    registry, ledger, access_key = _canonical_access_paths(
        root, dataset_artifact["sha256"], str(split.get("split_id", ""))
    )
    if test_access_ledger_path is not None and Path(test_access_ledger_path).resolve() != ledger:
        raise ModelLifecycleError("拒绝自定义 test ledger；必须使用 lifecycle_root 派生的唯一 canonical ledger")
    identity = {
        "checkpoint_sha256": checkpoint_artifact["sha256"],
        "dataset_sha256": dataset_artifact["sha256"],
        "split_manifest_sha256": split_artifact["sha256"],
        "feature_cache_manifest_sha256": cache_artifact["sha256"],
        "config_sha256": config_artifact["sha256"],
        "independent_audit_sha256": audit_artifact["sha256"],
        "source_tree_sha256": source_tree["sha256"],
        "split_id": str(split.get("split_id", "")),
        "project_common_root": str(common_root),
    }
    manifest: dict[str, Any] = {
        "schema_version": LIFECYCLE_SCHEMA_VERSION,
        "kind": "frozen_model_candidate",
        "status": "frozen",
        "candidate_id": _canonical_hash(identity)[:24],
        "created_at_utc": _utc_now(),
        "checkpoint": checkpoint_artifact,
        "dataset": dataset_artifact,
        "split_manifest": {**split_artifact, "split_id": identity["split_id"]},
        "feature_cache_manifest": {
            **cache_artifact,
            "cache_contract_sha256": cache_contract,
        },
        "config": config_artifact,
        "independent_audit": {
            **audit_artifact,
            "attestation_sha256": audit_artifact["sha256"],
        },
        "source_tree": source_tree,
        "checkpoint_compatibility_hashes": dict(compatibility),
        "validation_metrics": metrics,
        "candidate_reason_zh": reason,
        "project_common_root": str(common_root),
        "lifecycle_root": str(root),
        "canonical_registry": str(registry),
        "test_access_key": access_key,
        "test_access_ledger": str(ledger),
        "frozen_manifest_path": str(output),
    }
    manifest["manifest_content_sha256"] = _canonical_hash(manifest)
    descriptor = _locked_ledger(registry)
    try:
        registry_events = _read_locked_registry(descriptor)
        _atomic_create_json(output, manifest)
        _append_locked_registry_event(
            descriptor,
            registry_events,
            {
                "event_type": "candidate_registered",
                "candidate_id": manifest["candidate_id"],
                "dataset_sha256": dataset_artifact["sha256"],
                "split_id": identity["split_id"],
                "test_access_key": access_key,
                "canonical_ledger": str(ledger),
                "frozen_manifest_path": str(output),
                "frozen_manifest_sha256": sha256_file(output),
                "independent_audit_sha256": audit_artifact["sha256"],
            },
        )
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
    return manifest


def verify_frozen_candidate(manifest_path: str | Path) -> dict[str, Any]:
    """验证冻结清单本身及所有当前文件，拒绝任何冻结后漂移。"""
    path = Path(manifest_path).resolve()
    manifest = _read_json(path, "冻结候选 manifest")
    if manifest.get("schema_version") != LIFECYCLE_SCHEMA_VERSION:
        raise ModelLifecycleError("冻结候选 schema_version 不受支持")
    if manifest.get("kind") != "frozen_model_candidate" or manifest.get("status") != "frozen":
        raise ModelLifecycleError("文件不是有效的 frozen_model_candidate")
    stored_content_hash = manifest.get("manifest_content_sha256")
    hash_input = dict(manifest)
    hash_input.pop("manifest_content_sha256", None)
    if stored_content_hash != _canonical_hash(hash_input):
        raise ModelLifecycleError("冻结候选 manifest 内容哈希不一致")
    for field, description in (
        ("checkpoint", "checkpoint"),
        ("dataset", "建模数据"),
        ("split_manifest", "split manifest"),
        ("feature_cache_manifest", "feature cache manifest"),
        ("config", "训练配置"),
        ("independent_audit", "独立审计证明"),
    ):
        record = manifest.get(field, {})
        current = _artifact(record.get("path", ""), description)
        if current["sha256"] != record.get("sha256") or current[
            "size_bytes"
        ] != record.get("size_bytes"):
            raise ModelLifecycleError(f"{description}在候选冻结后发生漂移")
    split = _read_json(manifest["split_manifest"]["path"], "split manifest")
    cache = _read_json(manifest["feature_cache_manifest"]["path"], "feature cache manifest")
    audit = _read_json(manifest["independent_audit"]["path"], "独立审计证明")
    checkpoint = _load_checkpoint_metadata(Path(manifest["checkpoint"]["path"]))
    if split.get("status") != "passed" or not split.get("leakage_audit", {}).get(
        "entity_zero_overlap"
    ):
        raise ModelLifecycleError("冻结 split 不再满足 passed 与零重叠门禁")
    if split.get("split_id") != manifest["split_manifest"].get("split_id"):
        raise ModelLifecycleError("冻结 split_id 与当前 split manifest 不一致")
    if split.get("input_sha256") != manifest["dataset"].get("sha256"):
        raise ModelLifecycleError("冻结数据哈希与当前 split manifest 不一致")
    cache_contract = manifest["feature_cache_manifest"].get("cache_contract_sha256")
    if (
        cache.get("dataset_sha256") != manifest["dataset"].get("sha256")
        or cache.get("split_manifest_sha256") != manifest["split_manifest"].get("sha256")
        or cache.get("cache_contract_sha256") != cache_contract
    ):
        raise ModelLifecycleError("冻结 feature cache 合同不一致")
    _validate_independent_audit(
        audit,
        dataset_artifact=manifest["dataset"],
        split_artifact=manifest["split_manifest"],
        cache_artifact=manifest["feature_cache_manifest"],
        cache_contract_sha256=cache_contract,
    )
    if manifest["independent_audit"].get("attestation_sha256") != manifest[
        "independent_audit"
    ].get("sha256"):
        raise ModelLifecycleError("独立审计 attestation 哈希不一致")
    compatibility = checkpoint.get("compatibility_hashes", {})
    expected_compatibility = {
        "dataset": manifest["dataset"]["sha256"],
        "split_manifest": manifest["split_manifest"]["sha256"],
        "feature_cache": cache_contract,
        "config": manifest["config"]["sha256"],
    }
    if not isinstance(compatibility, Mapping) or any(
        compatibility.get(key) != value for key, value in expected_compatibility.items()
    ):
        raise ModelLifecycleError("冻结 checkpoint compatibility_hashes 不一致")
    if _canonical_bytes(checkpoint.get("validation_metrics", {})) != _canonical_bytes(
        manifest.get("validation_metrics", {})
    ):
        raise ModelLifecycleError("冻结验证指标与 checkpoint 不一致")
    if not str(manifest.get("candidate_reason_zh", "")).strip():
        raise ModelLifecycleError("冻结候选缺少选择理由")
    identity = {
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "dataset_sha256": manifest["dataset"]["sha256"],
        "split_manifest_sha256": manifest["split_manifest"]["sha256"],
        "feature_cache_manifest_sha256": manifest["feature_cache_manifest"]["sha256"],
        "config_sha256": manifest["config"]["sha256"],
        "independent_audit_sha256": manifest["independent_audit"]["sha256"],
        "source_tree_sha256": manifest["source_tree"]["sha256"],
        "split_id": manifest["split_manifest"]["split_id"],
        "project_common_root": manifest.get("project_common_root"),
    }
    if manifest.get("candidate_id") != _canonical_hash(identity)[:24]:
        raise ModelLifecycleError("冻结 candidate_id 与候选身份哈希不一致")
    derived_common_root, derived_root = derive_canonical_lifecycle_root(
        checkpoint_path=manifest["checkpoint"]["path"],
        dataset_path=manifest["dataset"]["path"],
        split_manifest_path=manifest["split_manifest"]["path"],
        feature_cache_manifest_path=manifest["feature_cache_manifest"]["path"],
        config_path=manifest["config"]["path"],
        source_roots=manifest.get("source_tree", {}).get("roots", []),
    )
    root = Path(manifest.get("lifecycle_root", "")).resolve()
    if (
        root != derived_root
        or manifest.get("project_common_root") != str(derived_common_root)
    ):
        raise ModelLifecycleError("lifecycle_root 不是由当前冻结资产确定性派生")
    if not _path_is_within(path, root) or manifest.get("frozen_manifest_path") != str(path):
        raise ModelLifecycleError("冻结候选不位于其声明的 lifecycle_root，或路径声明不一致")
    registry, ledger, access_key = _canonical_access_paths(
        root, manifest["dataset"]["sha256"], manifest["split_manifest"]["split_id"]
    )
    if (
        manifest.get("canonical_registry") != str(registry)
        or manifest.get("test_access_ledger") != str(ledger)
        or manifest.get("test_access_key") != access_key
    ):
        raise ModelLifecycleError("冻结候选未绑定 lifecycle_root 派生的 canonical registry/ledger")
    registry_events = read_candidate_registry(registry)
    matching_registration = [
        event
        for event in registry_events
        if event.get("event_type") == "candidate_registered"
        and event.get("candidate_id") == manifest["candidate_id"]
        and event.get("frozen_manifest_path") == str(path)
        and event.get("frozen_manifest_sha256") == sha256_file(path)
        and event.get("test_access_key") == access_key
        and event.get("canonical_ledger") == str(ledger)
        and event.get("independent_audit_sha256")
        == manifest["independent_audit"]["sha256"]
    ]
    if len(matching_registration) != 1:
        raise ModelLifecycleError("canonical registry 中不存在唯一且匹配的候选注册事件")
    roots = manifest.get("source_tree", {}).get("roots", [])
    current_source = sha256_source_tree(roots)
    frozen_source = manifest.get("source_tree", {})
    if (
        current_source["sha256"] != frozen_source.get("sha256")
        or current_source["file_count"] != frozen_source.get("file_count")
        or current_source["files"] != frozen_source.get("files")
    ):
        raise ModelLifecycleError("source tree 在候选冻结后发生漂移")
    return manifest


def _parse_ledger_bytes(payload: bytes) -> list[dict[str, Any]]:
    if not payload:
        return []
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not raw_line.strip():
            raise ModelLifecycleError(f"test access ledger 第 {line_number} 行为空，拒绝容错跳过")
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ModelLifecycleError(f"test access ledger 第 {line_number} 行损坏：{exc}") from exc
        if not isinstance(event, dict):
            raise ModelLifecycleError(f"test access ledger 第 {line_number} 行不是对象")
        expected_sequence = len(records) + 1
        if event.get("sequence") != expected_sequence:
            raise ModelLifecycleError(f"test access ledger 序号不连续：第 {line_number} 行")
        previous = records[-1]["event_sha256"] if records else None
        if event.get("previous_event_sha256") != previous:
            raise ModelLifecycleError(f"test access ledger 哈希链断裂：第 {line_number} 行")
        claimed = event.get("event_sha256")
        hash_input = dict(event)
        hash_input.pop("event_sha256", None)
        if claimed != _canonical_hash(hash_input):
            raise ModelLifecycleError(f"test access ledger 事件哈希错误：第 {line_number} 行")
        event_type = event.get("event_type")
        candidate_id = event.get("candidate_id")
        split_id = event.get("split_id")
        timestamp = event.get("timestamp_utc")
        if event_type not in {"authorized", "started", "completed", "failed"}:
            raise ModelLifecycleError(f"test access ledger 事件类型非法：第 {line_number} 行")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ModelLifecycleError(f"test access ledger 缺少 candidate_id：第 {line_number} 行")
        if not isinstance(split_id, str) or not split_id:
            raise ModelLifecycleError(f"test access ledger 缺少 split_id：第 {line_number} 行")
        if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
            raise ModelLifecycleError(f"test access ledger 时间戳非法：第 {line_number} 行")
        prior_candidate = [item for item in records if item.get("candidate_id") == candidate_id]
        prior_types = [item.get("event_type") for item in prior_candidate]
        if event_type == "authorized":
            if any(
                item.get("event_type") == "authorized" and item.get("split_id") == split_id
                for item in records
            ):
                raise ModelLifecycleError(f"test access ledger 对同一 split 重复授权：第 {line_number} 行")
        elif event_type == "started":
            if prior_types.count("authorized") != 1 or "started" in prior_types:
                raise ModelLifecycleError(f"test access ledger 的 start 状态迁移非法：第 {line_number} 行")
        elif event_type in {"completed", "failed"}:
            if prior_types.count("started") != 1 or any(
                item in {"completed", "failed"} for item in prior_types
            ):
                raise ModelLifecycleError(f"test access ledger 的终态迁移非法：第 {line_number} 行")
        records.append(event)
    return records


def read_test_access_ledger(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path).resolve()
    if not target.exists():
        return []
    return _parse_ledger_bytes(target.read_bytes())


def _parse_registry_bytes(payload: bytes) -> list[dict[str, Any]]:
    if not payload:
        return []
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not raw_line.strip():
            raise ModelLifecycleError(f"candidate registry 第 {line_number} 行为空")
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ModelLifecycleError(
                f"candidate registry 第 {line_number} 行损坏：{exc}"
            ) from exc
        if not isinstance(event, dict):
            raise ModelLifecycleError(f"candidate registry 第 {line_number} 行不是对象")
        if event.get("sequence") != len(records) + 1:
            raise ModelLifecycleError(f"candidate registry 序号不连续：第 {line_number} 行")
        previous = records[-1]["registry_event_sha256"] if records else None
        if event.get("previous_registry_event_sha256") != previous:
            raise ModelLifecycleError(f"candidate registry 哈希链断裂：第 {line_number} 行")
        claimed = event.get("registry_event_sha256")
        hash_input = dict(event)
        hash_input.pop("registry_event_sha256", None)
        if claimed != _canonical_hash(hash_input):
            raise ModelLifecycleError(f"candidate registry 事件哈希错误：第 {line_number} 行")
        event_type = event.get("event_type")
        if event_type not in {"candidate_registered", "test_authorization_claimed"}:
            raise ModelLifecycleError(f"candidate registry 事件类型非法：第 {line_number} 行")
        if not isinstance(event.get("candidate_id"), str) or not isinstance(
            event.get("test_access_key"), str
        ):
            raise ModelLifecycleError(f"candidate registry 身份字段缺失：第 {line_number} 行")
        if event_type == "candidate_registered":
            prior_same_manifest = [
                item
                for item in records
                if item.get("event_type") == "candidate_registered"
                and item.get("frozen_manifest_path") == event.get("frozen_manifest_path")
            ]
            if prior_same_manifest:
                raise ModelLifecycleError(
                    f"candidate registry 重复注册 manifest：第 {line_number} 行"
                )
        else:
            registrations = [
                item
                for item in records
                if item.get("event_type") == "candidate_registered"
                and item.get("candidate_id") == event.get("candidate_id")
                and item.get("test_access_key") == event.get("test_access_key")
            ]
            if not registrations:
                raise ModelLifecycleError(
                    f"candidate registry 在候选注册前声明测试授权：第 {line_number} 行"
                )
            if any(
                item.get("event_type") == "test_authorization_claimed"
                and item.get("test_access_key") == event.get("test_access_key")
                for item in records
            ):
                raise ModelLifecycleError(
                    f"candidate registry 对同一访问键重复声明授权：第 {line_number} 行"
                )
        prior_same_access = [
            item
            for item in records
            if item.get("test_access_key") == event.get("test_access_key")
        ]
        if any(
            item.get("canonical_ledger") != event.get("canonical_ledger")
            or item.get("dataset_sha256") != event.get("dataset_sha256")
            or item.get("split_id") != event.get("split_id")
            for item in prior_same_access
        ):
            raise ModelLifecycleError(
                f"candidate registry 对同一访问键声明了不同 ledger/资产：第 {line_number} 行"
            )
        records.append(event)
    return records


def read_candidate_registry(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path).resolve()
    if not target.exists():
        return []
    return _parse_registry_bytes(target.read_bytes())


def _locked_ledger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX)
    return descriptor


def _read_locked_ledger(descriptor: int) -> list[dict[str, Any]]:
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
    return _parse_ledger_bytes(b"".join(chunks))


def _read_locked_registry(descriptor: int) -> list[dict[str, Any]]:
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
    return _parse_registry_bytes(b"".join(chunks))


def _append_locked_registry_event(
    descriptor: int,
    events: list[dict[str, Any]],
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    event = {
        "schema_version": LIFECYCLE_SCHEMA_VERSION,
        "sequence": len(events) + 1,
        "timestamp_utc": _utc_now(),
        "previous_registry_event_sha256": (
            events[-1]["registry_event_sha256"] if events else None
        ),
        **dict(fields),
    }
    event["registry_event_sha256"] = _canonical_hash(event)
    os.write(descriptor, _canonical_bytes(event) + b"\n")
    os.fsync(descriptor)
    events.append(event)
    return event


def _append_locked_event(
    descriptor: int,
    events: list[dict[str, Any]],
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    event = {
        "schema_version": LIFECYCLE_SCHEMA_VERSION,
        "sequence": len(events) + 1,
        "timestamp_utc": _utc_now(),
        "previous_event_sha256": events[-1]["event_sha256"] if events else None,
        **dict(fields),
    }
    event["event_sha256"] = _canonical_hash(event)
    os.write(descriptor, _canonical_bytes(event) + b"\n")
    os.fsync(descriptor)
    events.append(event)
    return event


def _candidate_events(
    events: Iterable[Mapping[str, Any]], candidate_id: str
) -> list[dict[str, Any]]:
    return [dict(event) for event in events if event.get("candidate_id") == candidate_id]


def authorize_test_evaluation(
    *,
    frozen_manifest_path: str | Path,
    authorization_path: str | Path,
) -> dict[str, Any]:
    """为冻结候选签发唯一测试授权；同一 ledger/split 永不签发第二次。"""
    frozen_path = Path(frozen_manifest_path).resolve()
    frozen = verify_frozen_candidate(frozen_path)
    ledger_path = Path(frozen["test_access_ledger"]).resolve()
    registry_path = Path(frozen["canonical_registry"]).resolve()
    registry_descriptor = _locked_ledger(registry_path)
    try:
        registry_events = _read_locked_registry(registry_descriptor)
        access_key = frozen["test_access_key"]
        if any(
            event.get("event_type") == "test_authorization_claimed"
            and event.get("test_access_key") == access_key
            for event in registry_events
        ):
            raise ModelLifecycleError(
                "canonical registry 已记录该数据/split 的测试授权，拒绝第二次授权"
            )
        descriptor = _locked_ledger(ledger_path)
        try:
            events = _read_locked_ledger(descriptor)
            split_id = frozen["split_manifest"]["split_id"]
            if any(
                event.get("event_type") == "authorized" and event.get("split_id") == split_id
                for event in events
            ):
                raise ModelLifecycleError(f"split={split_id} 已签发过测试授权，拒绝第二次授权")
            nonce = secrets.token_hex(32)
            authorization: dict[str, Any] = {
                "schema_version": LIFECYCLE_SCHEMA_VERSION,
                "kind": "one_time_test_authorization",
                "candidate_id": frozen["candidate_id"],
                "split_id": split_id,
                "test_access_key": access_key,
                "issued_at_utc": _utc_now(),
                "frozen_manifest": str(frozen_path),
                "frozen_manifest_sha256": sha256_file(frozen_path),
                "authorization_nonce": nonce,
                "authorization_nonce_sha256": hashlib.sha256(
                    nonce.encode("ascii")
                ).hexdigest(),
                "test_access_ledger": str(ledger_path),
                "canonical_registry": str(registry_path),
            }
            authorization["authorization_content_sha256"] = _canonical_hash(authorization)
            auth_target = _atomic_create_json(authorization_path, authorization)
            authorization_file_hash = sha256_file(auth_target)
            event = _append_locked_event(
                descriptor,
                events,
                {
                    "event_type": "authorized",
                    "candidate_id": frozen["candidate_id"],
                    "split_id": split_id,
                    "test_access_key": access_key,
                    "frozen_manifest_sha256": sha256_file(frozen_path),
                    "authorization_path": str(auth_target),
                    "authorization_sha256": authorization_file_hash,
                },
            )
            registry_event = _append_locked_registry_event(
                registry_descriptor,
                registry_events,
                {
                    "event_type": "test_authorization_claimed",
                    "candidate_id": frozen["candidate_id"],
                    "dataset_sha256": frozen["dataset"]["sha256"],
                    "split_id": split_id,
                    "test_access_key": access_key,
                    "canonical_ledger": str(ledger_path),
                    "authorization_path": str(auth_target),
                    "authorization_sha256": authorization_file_hash,
                    "ledger_authorization_event_sha256": event["event_sha256"],
                },
            )
            return {
                **authorization,
                "authorization_file_sha256": authorization_file_hash,
                "ledger_event": event,
                "registry_event": registry_event,
            }
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
    finally:
        fcntl.flock(registry_descriptor, fcntl.LOCK_UN)
        os.close(registry_descriptor)


def _verify_authorization(
    frozen_path: Path,
    frozen: Mapping[str, Any],
    authorization_path: str | Path,
    events: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    auth_path = Path(authorization_path).resolve()
    authorization = _read_json(auth_path, "一次性测试授权")
    content_hash = authorization.get("authorization_content_sha256")
    hash_input = dict(authorization)
    hash_input.pop("authorization_content_sha256", None)
    if content_hash != _canonical_hash(hash_input):
        raise ModelLifecycleError("一次性测试授权内容哈希不一致")
    if authorization.get("kind") != "one_time_test_authorization":
        raise ModelLifecycleError("文件不是一次性测试授权")
    expected = {
        "candidate_id": frozen["candidate_id"],
        "split_id": frozen["split_manifest"]["split_id"],
        "test_access_key": frozen["test_access_key"],
        "frozen_manifest": str(frozen_path),
        "frozen_manifest_sha256": sha256_file(frozen_path),
        "test_access_ledger": str(Path(frozen["test_access_ledger"]).resolve()),
        "canonical_registry": str(Path(frozen["canonical_registry"]).resolve()),
    }
    for field, value in expected.items():
        if authorization.get(field) != value:
            raise ModelLifecycleError(f"一次性测试授权字段不匹配：{field}")
    nonce = authorization.get("authorization_nonce")
    if not isinstance(nonce, str) or hashlib.sha256(nonce.encode("ascii")).hexdigest() != (
        authorization.get("authorization_nonce_sha256")
    ):
        raise ModelLifecycleError("一次性测试授权 nonce 哈希不一致")
    auth_file_hash = sha256_file(auth_path)
    matching = [
        event
        for event in events
        if event.get("event_type") == "authorized"
        and event.get("candidate_id") == frozen["candidate_id"]
        and event.get("authorization_path") == str(auth_path)
        and event.get("authorization_sha256") == auth_file_hash
    ]
    if len(matching) != 1:
        raise ModelLifecycleError("ledger 中不存在唯一且匹配的一次性测试授权事件")
    registry_claims = [
        event
        for event in read_candidate_registry(frozen["canonical_registry"])
        if event.get("event_type") == "test_authorization_claimed"
        and event.get("candidate_id") == frozen["candidate_id"]
        and event.get("test_access_key") == frozen["test_access_key"]
        and event.get("authorization_path") == str(auth_path)
        and event.get("authorization_sha256") == auth_file_hash
        and event.get("ledger_authorization_event_sha256") == matching[0]["event_sha256"]
    ]
    if len(registry_claims) != 1:
        raise ModelLifecycleError("canonical registry 中不存在唯一且匹配的测试授权声明")
    return authorization, auth_file_hash


def start_test_evaluation(
    *,
    frozen_manifest_path: str | Path,
    authorization_path: str | Path,
    preflight_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """消费一次性授权并记录 test start；重复 start 必然失败。"""
    if not isinstance(preflight_evidence, Mapping):
        raise ModelLifecycleError("test start 必须携带 evaluator 生成的 preflight_evidence")
    cache_preflight = preflight_evidence.get("feature_cache_payloads")
    if not isinstance(cache_preflight, Mapping):
        raise ModelLifecycleError("preflight_evidence 缺少 feature_cache_payloads")
    if not isinstance(cache_preflight.get("verified_file_count"), int) or int(
        cache_preflight["verified_file_count"]
    ) <= 0:
        raise ModelLifecycleError("cache preflight 的 verified_file_count 非法")
    for field in ("manifest_sha256", "payload_set_sha256"):
        value = cache_preflight.get(field)
        if not isinstance(value, str) or len(value) != 64:
            raise ModelLifecycleError(f"cache preflight 缺少合法 {field}")
    frozen_path = Path(frozen_manifest_path).resolve()
    frozen = verify_frozen_candidate(frozen_path)
    cache_manifest = _read_json(
        frozen["feature_cache_manifest"]["path"], "冻结 feature cache manifest"
    )
    payload_records = [cache_manifest.get("protein_features", {})]
    for partition in ("train", "validation", "test"):
        payload_records.extend(cache_manifest.get("shards", {}).get(partition, []))
    payload_contract = [
        {"path": str(record.get("path", "")), "sha256": str(record.get("sha256", ""))}
        for record in payload_records
    ]
    expected_preflight = {
        "verified_file_count": len(payload_records),
        "manifest_sha256": frozen["feature_cache_manifest"]["sha256"],
        "payload_set_sha256": _canonical_hash(payload_contract),
    }
    observed_preflight = {
        field: cache_preflight.get(field) for field in expected_preflight
    }
    if observed_preflight != expected_preflight:
        raise ModelLifecycleError(
            "cache preflight 摘要未与冻结 feature cache 资产语义绑定："
            f"observed={observed_preflight}, expected={expected_preflight}"
        )
    ledger_path = Path(frozen["test_access_ledger"]).resolve()
    descriptor = _locked_ledger(ledger_path)
    try:
        events = _read_locked_ledger(descriptor)
        _, auth_hash = _verify_authorization(frozen_path, frozen, authorization_path, events)
        candidate_events = _candidate_events(events, frozen["candidate_id"])
        if any(event.get("event_type") == "started" for event in candidate_events):
            raise ModelLifecycleError("该候选的一次性测试授权已经被消费，拒绝重复 start")
        live_artifact_hashes = {
            field: sha256_file(Path(frozen[field]["path"]))
            for field in (
                "checkpoint",
                "dataset",
                "split_manifest",
                "feature_cache_manifest",
                "config",
            )
        }
        live_artifact_hashes["source_tree"] = sha256_source_tree(
            frozen["source_tree"]["roots"]
        )["sha256"]
        frozen_preflight = json.loads(
            _canonical_bytes(dict(preflight_evidence)).decode("utf-8")
        )
        return _append_locked_event(
            descriptor,
            events,
            {
                "event_type": "started",
                "candidate_id": frozen["candidate_id"],
                "split_id": frozen["split_manifest"]["split_id"],
                "frozen_manifest_sha256": sha256_file(frozen_path),
                "authorization_sha256": auth_hash,
                "live_artifact_hashes": live_artifact_hashes,
                "preflight_evidence": frozen_preflight,
            },
        )
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _finish_test_evaluation(
    *,
    frozen_manifest_path: str | Path,
    authorization_path: str | Path,
    event_type: str,
    details: Mapping[str, Any],
) -> dict[str, Any]:
    frozen_path = Path(frozen_manifest_path).resolve()
    frozen = verify_frozen_candidate(frozen_path)
    descriptor = _locked_ledger(Path(frozen["test_access_ledger"]).resolve())
    try:
        events = _read_locked_ledger(descriptor)
        _verify_authorization(frozen_path, frozen, authorization_path, events)
        candidate_events = _candidate_events(events, frozen["candidate_id"])
        starts = [event for event in candidate_events if event.get("event_type") == "started"]
        if len(starts) != 1:
            raise ModelLifecycleError("测试结束事件要求且仅允许一个已记录的 start")
        if any(event.get("event_type") in {"completed", "failed"} for event in candidate_events):
            raise ModelLifecycleError("测试已有终态，拒绝重复写入 complete/failed")
        return _append_locked_event(
            descriptor,
            events,
            {
                "event_type": event_type,
                "candidate_id": frozen["candidate_id"],
                "split_id": frozen["split_manifest"]["split_id"],
                "start_event_sha256": starts[0]["event_sha256"],
                **dict(details),
            },
        )
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def complete_test_evaluation(
    *, frozen_manifest_path: str | Path, authorization_path: str | Path, result_path: str | Path
) -> dict[str, Any]:
    result = _artifact(result_path, "测试结果")
    return _finish_test_evaluation(
        frozen_manifest_path=frozen_manifest_path,
        authorization_path=authorization_path,
        event_type="completed",
        details={"result": result},
    )


def fail_test_evaluation(
    *, frozen_manifest_path: str | Path, authorization_path: str | Path, error_zh: str
) -> dict[str, Any]:
    error = error_zh.strip()
    if not error:
        raise ModelLifecycleError("failed 事件必须包含非空中文错误说明")
    return _finish_test_evaluation(
        frozen_manifest_path=frozen_manifest_path,
        authorization_path=authorization_path,
        event_type="failed",
        details={
            "error_zh": error,
            "error_sha256": hashlib.sha256(error.encode("utf-8")).hexdigest(),
        },
    )


def verify_test_lifecycle(
    *, frozen_manifest_path: str | Path, authorization_path: str | Path | None = None
) -> dict[str, Any]:
    """只读验证冻结候选、哈希链和当前状态，不签发也不消费授权。"""
    frozen_path = Path(frozen_manifest_path).resolve()
    frozen = verify_frozen_candidate(frozen_path)
    ledger_path = Path(frozen["test_access_ledger"]).resolve()
    events = read_test_access_ledger(ledger_path)
    if authorization_path is not None:
        _verify_authorization(frozen_path, frozen, authorization_path, events)
    candidate_events = _candidate_events(events, frozen["candidate_id"])
    types = [str(event.get("event_type")) for event in candidate_events]
    if "completed" in types:
        state = "completed"
    elif "failed" in types:
        state = "failed"
    elif "started" in types:
        state = "started"
    elif "authorized" in types:
        state = "authorized"
    else:
        state = "frozen"
    return {
        "验证结果": "通过",
        "candidate_id": frozen["candidate_id"],
        "split_id": frozen["split_manifest"]["split_id"],
        "state": state,
        "event_count": len(candidate_events),
        "ledger_event_count": len(events),
        "ledger_sha256": sha256_file(ledger_path) if ledger_path.exists() else None,
    }
