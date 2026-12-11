from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import pyarrow.parquet as pq
from rdkit import Chem

from .settings import ServiceSettings


RELEASE_SCHEMA = "activity-change-serving-release-v1"
REQUIRED_SPLITS = ("sequence_cluster_holdout", "double_cold_sequence_scaffold")
CLASS_NAMES = ("decreased", "conserved", "increased")
M12_CLASS_NAMES = (
    "strong_decrease",
    "moderate_decrease",
    "conserved",
    "moderate_increase",
    "strong_increase",
)
LIMITED_DOMAIN_PYTHON_FORMATS = {
    "m12_endpoint_aware_python_v1",
    "m13_probabilistic_python_v1",
}
DOMAIN_DISTANCE_FIELDS = ("molecular_distance", "sequence_distance")
# P0-B01: these are entity-membership indicators (0/0.5/1), not distances.
# Keep parsing the legacy field names for backward compatibility but expose
# the correct name in the normalized output.
DOMAIN_MEMBERSHIP_FIELDS = ("source_destination_membership", "target_membership")
DOMAIN_VERSION_FIELDS = ("threshold_version", "index_version")
ALLOWED_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ModelServingError(RuntimeError):
    def __init__(self, error_code: str, message_zh: str, *, http_status: int = 503):
        super().__init__(message_zh)
        self.error_code = error_code
        self.message_zh = message_zh
        self.http_status = http_status


class InferenceAdapter(Protocol):
    def predict(
        self, protein_sequence: str, source_smiles: str, destination_smiles: str
    ) -> Mapping[str, Any]: ...


class TorchScriptStringAdapter:
    """Serving-only adapter for an accepted, self-contained TorchScript bundle.

    The scripted module must accept three strings in this exact order:
    protein sequence, canonical source SMILES and canonical destination SMILES.
    It must return the public numerical contract validated by
    :func:`validate_prediction_output`. Feature construction therefore remains
    frozen inside the accepted checkpoint and cannot silently drift in the web
    process.
    """

    def __init__(self, checkpoint: Path):
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - depends on deployment extra
            raise ModelServingError(
                "runtime_dependency_missing",
                "已发现发布清单，但当前网页环境没有安装模型运行时；模型保持关闭。",
            ) from exc
        try:
            self._torch = torch
            self._model = torch.jit.load(str(checkpoint), map_location="cpu")
            self._model.eval()
        except Exception as exc:
            raise ModelServingError(
                "checkpoint_load_failed", "checkpoint 无法作为已约定的 TorchScript 推理包加载。"
            ) from exc

    def predict(
        self, protein_sequence: str, source_smiles: str, destination_smiles: str
    ) -> Mapping[str, Any]:
        try:
            with self._torch.inference_mode():
                output = self._model(protein_sequence, source_smiles, destination_smiles)
        except Exception as exc:
            raise ModelServingError(
                "inference_failed", "模型推理失败；未返回任何预测值。", http_status=500
            ) from exc
        return _to_plain(output)


def _to_plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if hasattr(value, "detach"):
        tensor = value.detach().cpu()
        return tensor.item() if tensor.numel() == 1 else tensor.tolist()
    return value


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_sequence(value: str, *, maximum: int) -> str:
    sequence = "".join(value.split()).upper()
    if not sequence:
        raise ModelServingError("protein_sequence_required", "蛋白序列不能为空。", http_status=422)
    if len(sequence) > maximum:
        raise ModelServingError(
            "protein_sequence_too_long", f"蛋白序列超过 {maximum} 个残基限制。", http_status=422
        )
    unsupported = sorted(set(sequence) - ALLOWED_RESIDUES)
    if unsupported:
        raise ModelServingError(
            "unsupported_residue",
            "蛋白序列含不支持的残基：" + ", ".join(unsupported),
            http_status=422,
        )
    return sequence


def canonical_smiles(value: str, field_zh: str) -> str:
    if not value or len(value) > 2000:
        raise ModelServingError("invalid_structure", f"{field_zh}为空或超过长度限制。", http_status=422)
    molecule = Chem.MolFromSmiles(value)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ModelServingError("invalid_structure", f"无法解析{field_zh}为单组分分子。", http_status=422)
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelServingError("invalid_model_output", f"模型输出 {name} 不是数值。", http_status=500) from exc
    if not math.isfinite(number):
        raise ModelServingError("invalid_model_output", f"模型输出 {name} 含 NaN/Inf。", http_status=500)
    return number


def validate_prediction_output(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ModelServingError("invalid_model_output", "模型输出不是字段映射。", http_status=500)
    delta = _finite(payload.get("predicted_delta_pactivity"), "predicted_delta_pactivity")
    interval = payload.get("regression_interval")
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ModelServingError("invalid_model_output", "回归区间必须包含下限和上限。", http_status=500)
    lower, upper = (_finite(interval[0], "interval_lower"), _finite(interval[1], "interval_upper"))
    if lower > delta or delta > upper:
        raise ModelServingError("invalid_model_output", "回归点估计不在返回区间内。", http_status=500)
    declared_class_names = payload.get("class_names")
    if declared_class_names is None:
        class_names = CLASS_NAMES
    elif tuple(declared_class_names) == M12_CLASS_NAMES:
        class_names = M12_CLASS_NAMES
    else:
        raise ModelServingError("invalid_model_output", "模型分类合同不受支持。", http_status=500)
    raw_probabilities = payload.get("class_probabilities")
    if isinstance(raw_probabilities, Mapping):
        probabilities = {name: _finite(raw_probabilities.get(name), name) for name in class_names}
    elif isinstance(raw_probabilities, (list, tuple)) and len(raw_probabilities) == len(class_names):
        probabilities = {name: _finite(raw_probabilities[index], name) for index, name in enumerate(class_names)}
    else:
        raise ModelServingError("invalid_model_output", "分类概率字段不完整。", http_status=500)
    if any(value < 0 or value > 1 for value in probabilities.values()) or not math.isclose(
        sum(probabilities.values()), 1.0, abs_tol=1e-4
    ):
        raise ModelServingError("invalid_model_output", "分类概率非法或总和不为 1。", http_status=500)
    domain = payload.get("applicability_domain")
    if not isinstance(domain, Mapping) or domain.get("status") not in {
        "in-domain", "near-domain", "out-of-domain"
    }:
        raise ModelServingError("invalid_model_output", "适用域状态缺失或非法。", http_status=500)
    normalized_domain = dict(domain)
    missing_distance_fields: list[str] = []
    invalid_distance_fields: list[str] = []
    for key in DOMAIN_DISTANCE_FIELDS:
        raw_value = domain.get(key)
        if raw_value is None:
            missing_distance_fields.append(key)
            normalized_domain[key] = None
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            invalid_distance_fields.append(key)
            normalized_domain[key] = None
            continue
        if isinstance(raw_value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
            invalid_distance_fields.append(key)
            normalized_domain[key] = None
            continue
        normalized_domain[key] = value
    missing_version_fields = [
        key for key in DOMAIN_VERSION_FIELDS
        if not isinstance(domain.get(key), str) or not str(domain.get(key)).strip()
    ]
    for key in DOMAIN_VERSION_FIELDS:
        normalized_domain[key] = str(domain[key]).strip() if key not in missing_version_fields else None
    uncertainty = payload.get("uncertainty")
    if not isinstance(uncertainty, Mapping):
        raise ModelServingError("invalid_model_output", "不确定性字段缺失。", http_status=500)
    normalized_uncertainty = dict(uncertainty)
    for key in ("standard_deviation", "interval_width"):
        if key in normalized_uncertainty:
            normalized_uncertainty[key] = _finite(normalized_uncertainty[key], key)
    decision_reason_codes: list[str] = []
    out_of_domain = domain.get("status") == "out-of-domain"
    if out_of_domain:
        decision_reason_codes.append("applicability_domain_out_of_domain")
    if missing_distance_fields:
        decision_reason_codes.append("applicability_domain_distance_missing")
    if invalid_distance_fields:
        decision_reason_codes.append("applicability_domain_distance_invalid")
    if missing_version_fields:
        decision_reason_codes.append("applicability_domain_provenance_missing")
    # Cold-start inputs still receive the complete numerical/classification
    # result requested by the user, but never become automatically rankable.
    # Missing/invalid provenance remains a hard abstention because the output
    # contract itself cannot then be audited.
    abstain = bool(missing_distance_fields or invalid_distance_fields or missing_version_fields)
    predicted_class = None if abstain else max(probabilities, key=probabilities.get)
    if abstain:
        decision_reason_zh = (
            "适用域成员关系或版本证据缺失、非法；服务端拒绝给出活性方向判断。"
        )
    elif out_of_domain:
        decision_reason_zh = "冷启动输入已返回完整研究预览预测；结果不具备自动排序资格，必须实验验证。"
    else:
        decision_reason_zh = "适用域及其距离、阈值和索引版本完整，允许展示非因果方向预测。"
    normalized_domain["distance_validation"] = {
        "missing_fields": missing_distance_fields,
        "invalid_fields": invalid_distance_fields,
        "missing_version_fields": missing_version_fields,
    }
    # P0-B01: expose membership-indicator naming. These values are 0/0.5/1
    # entity-membership scores, not molecular or sequence distances.
    normalized_domain["source_destination_membership"] = normalized_domain.get("molecular_distance")
    normalized_domain["target_membership"] = normalized_domain.get("sequence_distance")
    normalized_domain["membership_note"] = (
        "数值为训练实体成员关系指示 (0=冷启动, 0.5=部分已见, 1=已见)，不是分子或序列距离。"
    )
    return {
        "predicted_delta_pactivity": delta,
        "regression_interval": {"lower": lower, "upper": upper},
        "class_names": list(class_names),
        "class_probabilities": probabilities,
        "predicted_class": predicted_class,
        "decision_status": "abstain" if abstain else "direction_available",
        "decision_reason_codes": decision_reason_codes,
        "decision_reason_zh": decision_reason_zh,
        "ranking_eligible": not abstain and not out_of_domain,
        "applicability_domain": normalized_domain,
        "uncertainty": normalized_uncertainty,
    }


@dataclass(frozen=True)
class ReleaseArtifact:
    path: Path
    sha256: str


class ActivityChangeModelService:
    def __init__(self, settings: ServiceSettings):
        self.settings = settings
        self.manifest: dict[str, Any] | None = None
        self.model_card_text: str | None = None
        self.target_sequences: dict[str, str] = {}
        self.protein_sequence_hashes: set[str] = set()
        self.adapter: InferenceAdapter | None = None
        self.adapter_format: str | None = None
        self._status = self._load_release()

    @property
    def status(self) -> dict[str, Any]:
        return dict(self._status)

    @property
    def available(self) -> bool:
        return bool(self._status.get("published")) and self.adapter is not None

    def _unavailable(self, code: str, reason: str, *, gate_checks: list[dict] | None = None) -> dict:
        return {
            "published": False,
            "model_release_mode": self.settings.activity_change_release_mode,
            "state": "未发布",
            "error_code": code,
            "reason_zh": reason,
            "gate_checks": gate_checks or [],
            "prediction_values_available": False,
            "historical_evidence_available": True,
        }

    def _artifact(self, root: Path, section: Mapping[str, Any], name: str) -> ReleaseArtifact:
        relative = section.get("path")
        expected = str(section.get("sha256", "")).lower()
        if not isinstance(relative, str) or not relative or not SHA256_PATTERN.fullmatch(expected):
            raise ModelServingError("invalid_release_manifest", f"{name} 路径或 SHA256 字段非法。")
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ModelServingError("artifact_path_escape", f"{name} 路径越出发布目录。") from exc
        if not path.is_file():
            raise ModelServingError("release_artifact_missing", f"缺少 {name} 文件。")
        if sha256_file(path) != expected:
            raise ModelServingError("release_artifact_hash_mismatch", f"{name} SHA256 校验失败。")
        return ReleaseArtifact(path, expected)

    def _load_target_sequences(self, artifact: ReleaseArtifact, file_format: str) -> dict[str, str]:
        if file_format == "parquet":
            rows = pq.read_table(artifact.path).to_pylist()
        elif file_format == "json":
            value = json.loads(artifact.path.read_text(encoding="utf-8"))
            rows = value if isinstance(value, list) else value.get("targets", [])
        else:
            raise ModelServingError("unsupported_sequence_mapping", "target→sequence 映射格式不受支持。")
        result: dict[str, str] = {}
        for row in rows:
            target = str(row.get("target_chembl_id", "")).strip().upper()
            status = str(row.get("mapping_status", "mapped_single_sequence"))
            if not target or status not in {"mapped", "mapped_single_sequence"}:
                continue
            sequence = normalize_sequence(
                str(row.get("protein_sequence", "")), maximum=self.settings.activity_change_max_sequence_length
            )
            if target in result and result[target] != sequence:
                raise ModelServingError("ambiguous_target_sequence", f"{target} 在发布映射中对应多个序列。")
            result[target] = sequence
        if not result:
            raise ModelServingError("empty_sequence_mapping", "验收映射中没有可用 target→sequence 记录。")
        return result

    def _load_release(self) -> dict[str, Any]:
        checks: list[dict] = []
        if not self.settings.activity_change_model_enabled:
            return self._unavailable("model_feature_disabled", "模型功能开关默认为关闭；历史统计功能不受影响。")
        # P0-A02: the direct-checkpoint bypass is removed.  A bare
        # ``activity_change_m11_checkpoint`` path may no longer auto-generate a
        # synthetic manifest and report ``published=true``.  The only path to a
        # published model is a fully validated release manifest.
        manifest_path = self.settings.activity_change_release_manifest
        if manifest_path is None or not manifest_path.is_file():
            return self._unavailable("release_manifest_missing", "没有找到已验收的模型发布 manifest。")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != RELEASE_SCHEMA:
                raise ModelServingError("invalid_release_manifest", "发布 manifest schema 版本不受支持。")
            if manifest.get("release_status") != "accepted" or manifest.get("approved_for_serving") is not True:
                raise ModelServingError("release_not_accepted", "模型发布门禁尚未验收通过。")
            for key in ("model_version", "feature_version", "data_version"):
                if not isinstance(manifest.get(key), str) or not manifest[key].strip():
                    raise ModelServingError("invalid_release_manifest", f"发布 manifest 缺少 {key}。")
            if not isinstance(manifest.get("data_evidence"), Mapping) or not manifest["data_evidence"]:
                raise ModelServingError("invalid_release_manifest", "发布 manifest 缺少数据证据摘要。")
            if (manifest.get("calibration") or {}).get("status") != "passed":
                raise ModelServingError("calibration_gate_failed", "校准门禁未通过，模型不能发布。")
            checks.append({"check":"release_acceptance","passed":True})
            checkpoint_section = manifest.get("checkpoint") or {}
            checkpoint_format = str(checkpoint_section.get("format") or "")
            split_evidence = manifest.get("split_evidence") or {}
            if checkpoint_format in LIMITED_DOMAIN_PYTHON_FORMATS:
                allowed_scopes = (
                    {"research_preview_limited_domain"}
                    if checkpoint_format == "m12_endpoint_aware_python_v1"
                    else {"released_limited_domain"}
                )
                if manifest.get("serving_scope") not in allowed_scopes:
                    model_name = "M12" if checkpoint_format.startswith("m12") else "M13"
                    raise ModelServingError("invalid_serving_scope", f"{model_name} 发布范围与服务合同不一致。")
                required_scenarios = (
                    "iid_seen_node", "replacement_cold", "sequence_cluster_holdout",
                    "double_cold_sequence_scaffold",
                )
                for split in required_scenarios:
                    evidence = split_evidence.get(split) or {}
                    if evidence.get("status") not in {"passed", "evaluated_no_go"}:
                        raise ModelServingError("split_gate_failed", f"M12 场景 {split} 尚未完成验收。")
                if split_evidence.get("iid_seen_node", {}).get("status") != "passed":
                    raise ModelServingError("split_gate_failed", "IID 域内场景未通过验收。")
                checks.append({"check":"limited_domain_scenarios","passed":True,"splits":list(required_scenarios)})
            else:
                for split in REQUIRED_SPLITS:
                    evidence = split_evidence.get(split) or {}
                    if evidence.get("status") != "passed" or evidence.get("entity_zero_overlap") is not True:
                        raise ModelServingError("split_gate_failed", f"必需 split {split} 未通过零泄漏验收。")
                checks.append({"check":"required_splits","passed":True,"splits":list(REQUIRED_SPLITS)})
            root = manifest_path.resolve().parent
            model_card_section = manifest.get("model_card") or {}
            mapping_section = manifest.get("target_sequence_mapping") or {}
            checkpoint = self._artifact(root, checkpoint_section, "checkpoint")
            model_card = self._artifact(root, model_card_section, "model card")
            mapping = self._artifact(root, mapping_section, "target→sequence mapping")
            if checkpoint_format not in {"torchscript_activity_change_v1", *LIMITED_DOMAIN_PYTHON_FORMATS}:
                raise ModelServingError("unsupported_checkpoint_format", "checkpoint 不是受支持的推理发布格式。")
            if model_card_section.get("status") != "accepted":
                raise ModelServingError("model_card_not_accepted", "model card 尚未验收。")
            artifact_names = ["checkpoint", "model_card", "target_sequence_mapping"]
            if checkpoint_format in LIMITED_DOMAIN_PYTHON_FORMATS:
                feature_sections = manifest.get("feature_artifacts") or {}
                graphmvp = self._artifact(root, feature_sections.get("graphmvp_checkpoint") or {}, "GraphMVP checkpoint")
                esm_cache = self._artifact(root, feature_sections.get("esm_cache") or {}, "ESM cache")
                evaluation = self._artifact(root, manifest.get("evaluation_artifact") or {}, "model evaluation")
                data_manifest = self._artifact(root, manifest.get("data_manifest_artifact") or {}, "data manifest")
                artifact_names.extend(["graphmvp_checkpoint", "esm_cache", "evaluation", "data_manifest"])
                checks.append({"check":"artifact_hashes","passed":True,"artifacts":artifact_names})
                if checkpoint_format == "m13_probabilistic_python_v1":
                    from .m13_inference import M13CheckpointAdapter

                    adapter = M13CheckpointAdapter(
                        checkpoint=checkpoint.path,
                        graphmvp_checkpoint=graphmvp.path,
                        esm_cache=esm_cache.path,
                        train_data=mapping.path,
                        uncertainty_reference=(manifest.get("uncertainty") or {}).get("sigma_quantiles") or {},
                    )
                else:
                    from .m12_inference import M12CheckpointAdapter

                    adapter = M12CheckpointAdapter(
                        checkpoint=checkpoint.path,
                        graphmvp_checkpoint=graphmvp.path,
                        esm_cache=esm_cache.path,
                        train_data=mapping.path,
                        calibration_temperatures=(manifest.get("calibration") or {}).get("temperatures") or {},
                    )
                target_sequences = adapter.target_sequences
            else:
                target_sequences = self._load_target_sequences(mapping, str(mapping_section.get("format", "")))
                checks.append({"check":"artifact_hashes","passed":True,"artifacts":artifact_names})
                adapter = TorchScriptStringAdapter(checkpoint.path)
            model_card_text = model_card.path.read_text(encoding="utf-8")
            if not model_card_text.strip():
                raise ModelServingError("empty_model_card", "model card 内容为空。")
            self.manifest = manifest
            self.model_card_text = model_card_text
            self.target_sequences = target_sequences
            self.protein_sequence_hashes = set(getattr(adapter, "cached_sequence_hashes", ())) or {
                hashlib.sha256(sequence.encode("ascii")).hexdigest()
                for sequence in target_sequences.values()
            }
            self.adapter = adapter
            self.adapter_format = checkpoint_format
            adapter_status = getattr(adapter, "status_details", {})
            return {
                "published": True,
                "model_release_mode": manifest.get("serving_scope", "released"),
                "state": (
                    "已上线（有限域）" if checkpoint_format == "m13_probabilistic_python_v1"
                    else "研究预览" if checkpoint_format == "m12_endpoint_aware_python_v1"
                    else "已发布"
                ),
                "error_code": None,
                "reason_zh": manifest.get("release_reason_zh") or "checkpoint、model card、manifest、必需 split 与文件哈希均通过发布门禁。",
                "prediction_values_available": True,
                "historical_evidence_available": True,
                "model_version": manifest.get("model_version"),
                "feature_version": manifest.get("feature_version"),
                "data_version": manifest.get("data_version"),
                "calibration_status": (manifest.get("calibration") or {}).get("status"),
                "required_splits": list(split_evidence),
                "gate_checks": checks,
                "model_card_endpoint": "/v1/models/activity-change/model-card",
                **adapter_status,
            }
        except ModelServingError as exc:
            self.manifest = None
            self.adapter = None
            self.adapter_format = None
            return self._unavailable(exc.error_code, exc.message_zh, gate_checks=checks)
        except Exception:
            self.manifest = None
            self.adapter = None
            self.adapter_format = None
            return self._unavailable("release_load_failed", "模型发布包读取失败；模型保持关闭。", gate_checks=checks)

    def predict(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if not self.available or self.adapter is None or self.manifest is None:
            raise ModelServingError(
                str(self._status.get("error_code") or "model_unavailable"),
                str(self._status.get("reason_zh") or "模型尚未发布。"),
            )
        source = canonical_smiles(str(request.get("source_smiles", "")), "源分子")
        destination = canonical_smiles(str(request.get("destination_smiles", "")), "目标分子")
        if source == destination:
            raise ModelServingError("identical_structures", "源分子与目标分子相同，无法定义替换方向。", http_status=422)
        target = str(request.get("target_chembl_id") or "").strip().upper() or None
        supplied = request.get("protein_sequence")
        supplied_sequence = normalize_sequence(
            str(supplied), maximum=self.settings.activity_change_max_sequence_length
        ) if supplied else None
        mapped_sequence = self.target_sequences.get(target) if target else None
        if target and mapped_sequence is None and supplied_sequence is None:
            raise ModelServingError(
                "target_sequence_selection_required",
                "该靶点没有发布序列；请先自动解析并选择一条蛋白序列。",
                http_status=422,
            )
        if (
            self.adapter_format not in LIMITED_DOMAIN_PYTHON_FORMATS
            and mapped_sequence and supplied_sequence and mapped_sequence != supplied_sequence
        ):
            raise ModelServingError("target_sequence_mismatch", "用户序列与发布包中的 target 序列不一致。", http_status=422)
        sequence = supplied_sequence or mapped_sequence
        if sequence is None:
            raise ModelServingError("target_or_sequence_required", "必须提供目标 ID 或蛋白序列。", http_status=422)
        try:
            if self.adapter_format in LIMITED_DOMAIN_PYTHON_FORMATS:
                raw_output = self.adapter.predict({
                    **request,
                    "source_smiles": source,
                    "destination_smiles": destination,
                    "protein_sequence": sequence,
                })
            else:
                raw_output = self.adapter.predict(sequence, source, destination)
        except ModelServingError:
            raise
        except ValueError as exc:
            raise ModelServingError("model_input_invalid", str(exc), http_status=422) from exc
        except Exception as exc:
            raise ModelServingError(
                "inference_failed", "模型推理失败；没有返回预测值。", http_status=500
            ) from exc
        output = validate_prediction_output(raw_output)
        risk_threshold = float(
            (self.manifest.get("uncertainty") or {}).get("automatic_ranking_risk_threshold", 80.0)
        )
        risk_score = output["uncertainty"].get("decision_risk_score")
        if risk_score is not None and float(risk_score) >= risk_threshold:
            output["ranking_eligible"] = False
            output["decision_reason_codes"].append("high_model_uncertainty")
            output["decision_reason_zh"] = (
                f"模型决策风险分数 {float(risk_score):.1f} 达到人工复核门槛 {risk_threshold:.0f}；"
                "完整预测可展示，但不进入自动排序。"
            )
        if output["applicability_domain"].get("status") == "near-domain":
            output["ranking_eligible"] = False
            output["decision_reason_codes"].append("research_preview_not_ranking_eligible")
            output["decision_reason_zh"] = str(
                raw_output.get("applicability_domain", {}).get("reason_zh")
                or "接近适用域边界，仅展示研究预览数值，不进入确定性排序。"
            )
        warnings = list(raw_output.get("adapter_warnings") or []) + list(self.manifest.get("warnings") or [])
        if output["decision_status"] == "abstain":
            warnings.append(
                "【停止：适用域拒答】适用域外或必要距离/版本证据缺失、非法；"
                "不提供提高/降低/保持方向判断，禁止用于确定性排序。"
            )
        warnings.append("模型输出不是历史同 assay 证据，不构成因果结论，必须经实验验证。")
        return {
            **output,
            **{
                key: raw_output[key]
                for key in (
                    "five_class_probabilities", "five_class_labels_zh", "raw_model_class",
                    "endpoint_components", "standard_type", "context_smiles", "source_fragment",
                    "destination_fragment", "inference_latency_ms", "five_class_boundaries",
                    "predictive_intervals", "distribution_features",
                )
                if key in raw_output
            },
            "target_chembl_id": target,
            "sequence_source": str(raw_output.get("sequence_source") or (
                "user_and_release_match" if supplied_sequence and mapped_sequence == supplied_sequence
                else "selected_external_sequence" if supplied_sequence
                else "versioned_target_mapping"
            )),
            "canonical_source_smiles": source,
            "canonical_destination_smiles": destination,
            "direction_definition": "ΔpActivity = 目标分子 pActivity − 源分子 pActivity",
            "model_version": self.manifest.get("model_version"),
            "feature_version": self.manifest.get("feature_version"),
            "data_version": self.manifest.get("data_version"),
            "calibration_status": (self.manifest.get("calibration") or {}).get("status"),
            "split_evidence": self.manifest.get("split_evidence"),
            "data_evidence": self.manifest.get("data_evidence"),
            "warnings": warnings,
            "claim_boundary_zh": "仅作模型辅助设计假设；不参与历史证据默认排序，必须实验验证。",
        }
