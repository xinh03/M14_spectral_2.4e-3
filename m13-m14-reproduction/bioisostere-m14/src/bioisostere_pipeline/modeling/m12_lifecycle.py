"""M12 训练/测试生命周期门禁。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data import sha256_file


def load_m12_manifest(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    artifacts = payload.get("artifacts", {})
    required = {"train_clean", "validation", "test"}
    missing = sorted(required - set(artifacts))
    if missing:
        raise ValueError(f"M12 manifest 缺少 artifacts：{missing}")
    for name in required:
        artifact = artifacts[name]
        artifact_path = Path(artifact["path"]).resolve()
        if not artifact_path.is_file():
            raise FileNotFoundError(f"M12 {name} 文件不存在：{artifact_path}")
        observed = sha256_file(artifact_path)
        if observed != artifact["sha256"]:
            raise RuntimeError(
                f"M12 {name} SHA 不一致：{observed} != {artifact['sha256']}"
            )
    return payload


def assert_m12_development_paths(
    *, train: Path, validation: Path, manifest_path: Path
) -> dict[str, Any]:
    manifest = load_m12_manifest(manifest_path)
    artifacts = manifest["artifacts"]
    expected_train = Path(artifacts["train_clean"]["path"]).resolve()
    expected_validation = Path(artifacts["validation"]["path"]).resolve()
    if train.resolve() != expected_train:
        raise RuntimeError(f"M12 训练路径必须固定为 {expected_train}")
    if validation.resolve() != expected_validation:
        raise RuntimeError(f"M12 validation 路径必须固定为 {expected_validation}")
    for pair, audit in manifest.get("overlap_audit", {}).items():
        if any(int(value) != 0 for value in audit.values()):
            raise RuntimeError(f"M12 manifest 隔离审计失败：{pair}={audit}")
    return manifest


def assert_m12_checkpoint_allowed(
    checkpoint: dict[str, Any], *, mode: str
) -> None:
    """禁止把任何 M11 监督权重带入 M12；resume 仅允许同一 M12 run。"""
    config = checkpoint.get("config", {})
    train_value = str(config.get("train", ""))
    model_version = str(config.get("model_version", ""))
    normalized = train_value.replace("\\", "/").lower()
    if "/m11/" in normalized or "m11_full" in normalized:
        raise RuntimeError("M11 checkpoint 与 M12 test 存在监督证据重叠，禁止使用")
    if mode == "resume" and model_version != "m12":
        raise RuntimeError("M12 resume 只允许恢复 model_version=m12 的同构 checkpoint")
    if mode not in {"resume", "warm_start"}:
        raise ValueError("mode 只能为 resume/warm_start")


def assert_m12_test_authorized(
    *, checkpoint: dict[str, Any], manifest_path: Path, test_path: Path
) -> dict[str, Any]:
    manifest = load_m12_manifest(manifest_path)
    expected = Path(manifest["artifacts"]["test"]["path"]).resolve()
    if test_path.resolve() != expected:
        raise RuntimeError(f"正式 M12 总测试路径必须为 {expected}")
    config = checkpoint.get("config", {})
    if str(config.get("model_version")) != "m12":
        raise RuntimeError("M12 test 只接受 model_version=m12 checkpoint")
    assert_m12_checkpoint_allowed(checkpoint, mode="resume")
    expected_train = Path(manifest["artifacts"]["train_clean"]["path"]).resolve()
    expected_validation = Path(manifest["artifacts"]["validation"]["path"]).resolve()
    if Path(config.get("train", "")).resolve() != expected_train:
        raise RuntimeError("checkpoint 的 M12 train 路径不一致")
    if Path(config.get("validation", "")).resolve() != expected_validation:
        raise RuntimeError("checkpoint 的 M12 validation 路径不一致")
    return manifest
