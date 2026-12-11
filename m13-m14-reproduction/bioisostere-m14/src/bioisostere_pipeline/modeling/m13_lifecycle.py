"""M13 训练与已打开 M12 test 的 post-hoc 评价门禁。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .m12_lifecycle import load_m12_manifest


def assert_m13_posthoc_test_authorized(
    *, checkpoint: dict[str, Any], manifest_path: Path, test_path: Path
) -> dict[str, Any]:
    """只允许同一冻结 train/validation 上的 M13 进入已打开 test。

    该门禁不把 M12 test 重新定义为 blind test；调用方必须在输出状态中明确
    标记 post-hoc，且不得用结果继续选择 M13 checkpoint 或超参数。
    """
    manifest = load_m12_manifest(manifest_path)
    artifacts = manifest["artifacts"]
    expected_test = Path(artifacts["test"]["path"]).resolve()
    if test_path.resolve() != expected_test:
        raise RuntimeError(f"M13 post-hoc test 路径必须为 {expected_test}")
    config = dict(checkpoint.get("config") or {})
    if str(config.get("model_version")) != "m13":
        raise RuntimeError("M13 evaluator 只接受 model_version=m13 checkpoint")
    if float(config.get("lambda_cls", float("nan"))) != 0.0:
        raise RuntimeError("M13 checkpoint 必须满足 lambda_cls=0")
    expected_train = Path(artifacts["train_clean"]["path"]).resolve()
    expected_validation = Path(artifacts["validation"]["path"]).resolve()
    if Path(config.get("train", "")).resolve() != expected_train:
        raise RuntimeError("M13 checkpoint 的 train 路径与冻结 manifest 不一致")
    if Path(config.get("validation", "")).resolve() != expected_validation:
        raise RuntimeError("M13 checkpoint 的 validation 路径与冻结 manifest 不一致")
    return manifest
