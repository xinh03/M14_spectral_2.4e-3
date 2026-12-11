"""Manifest-gated M13 unified probabilistic inference for the web application."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

from bioisostere_pipeline.modeling.endpoint_tasks import ORDINAL_FIVE_CLASS_NAMES

from .activity_classes import FIVE_CLASS_BOUNDARIES, FIVE_CLASS_LABELS_ZH, five_class_name
from .m12_inference import M12CheckpointAdapter, _canonical_smiles, _sha256_file
from .runtime_protein import RuntimeESM2Encoder


DEFAULT_SIGMA_QUANTILES = {
    "Ki": ((0.05, 0.0531), (0.10, 0.0773), (0.25, 0.1384), (0.50, 0.2177),
           (0.75, 0.3234), (0.90, 0.4784), (0.95, 0.6028), (0.99, 0.9648)),
    "Kd": ((0.05, 0.0500), (0.10, 0.0505), (0.25, 0.0652), (0.50, 0.1091),
           (0.75, 0.1653), (0.90, 0.2675), (0.95, 0.4058), (0.99, 1.3255)),
}


def _sigma_percentile(value: float, reference: Sequence[Sequence[float]]) -> float:
    points = sorted((float(probability), float(cutoff)) for probability, cutoff in reference)
    if not points:
        return 50.0
    if value <= points[0][1]:
        return 100.0 * points[0][0] * max(0.0, value / max(points[0][1], 1e-9))
    for (left_p, left_v), (right_p, right_v) in zip(points, points[1:], strict=False):
        if value <= right_v:
            fraction = (value - left_v) / max(right_v - left_v, 1e-9)
            return 100.0 * (left_p + fraction * (right_p - left_p))
    last_p, last_v = points[-1]
    tail = min(1.0, max(0.0, (value - last_v) / max(last_v, 1e-9)))
    return 100.0 * (last_p + tail * (1.0 - last_p))


class M13CheckpointAdapter(M12CheckpointAdapter):
    """Load M13 best.pt and expose its single-distribution serving contract."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        graphmvp_checkpoint: Path,
        esm_cache: Path,
        train_data: Path,
        uncertainty_reference: Mapping[str, Sequence[Sequence[float]]] | None = None,
    ) -> None:
        import torch

        from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
            M13ProbabilisticEndpointDelta,
        )
        from bioisostere_pipeline.modeling.graphmvp_adapter import GraphMVPEncoder

        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        for path, name in (
            (checkpoint, "M13 best.pt"),
            (graphmvp_checkpoint, "GraphMVP checkpoint"),
            (esm_cache, "ESM-2 pooled cache"),
            (train_data, "M13 train/domain mapping"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"缺少{name}：{path}")

        started = time.perf_counter()
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
        config = dict(payload.get("config") or {})
        if config.get("model_version") != "m13" or config.get("protein_mode") != "pooled":
            raise ValueError("checkpoint 不是约定的 M13 pooled-protein 概率架构")
        model = M13ProbabilisticEndpointDelta(
            dimension=384,
            heads=8,
            interaction_layers=int(config["interaction_layers"]),
            protein_latent_count=int(config["protein_latents"]),
            protein_layers=2,
            fragment_cross_layers=int(config["fragment_cross_layers"]),
            shell_hops=int(config.get("shell_hops", 2)),
            endpoint_dim=16,
            dropout=float(config["dropout"]),
            sigma_floor=float(config.get("sigma_floor", 0.05)),
            initial_sigma=float(config.get("initial_sigma", 0.40)),
            scale_mode=str(config.get("scale_mode", "heteroscedastic")),
            detach_scale_features=bool(config.get("detach_scale_features", False)),
            kd_residual_adapter_dim=int(config.get("kd_residual_adapter_dim", 0)),
        )
        model.load_state_dict(payload["model"], strict=True)
        model.eval().requires_grad_(False)

        esm = torch.load(str(esm_cache), map_location="cpu", weights_only=False)
        features = esm["features"].float()
        if features.ndim != 2 or features.shape[1] != 961:
            raise ValueError(f"ESM pooled cache 形状非法：{tuple(features.shape)}")
        self._esm_index = {
            str(value): index for index, value in enumerate(esm["sequence_sha256_by_index"])
        }
        self._protein_mean = features[:, :480].contiguous()
        self._protein_max = features[:, 480:960].contiguous()

        columns = [
            "target_chembl_id", "protein_sequence", "sequence_sha256",
            "molecule_a_smiles", "molecule_b_smiles", "context_smiles",
            "undirected_replacement", "sequence_cluster",
        ]
        domain = pq.read_table(train_data, columns=columns).to_pydict()
        self._target_sequences, self._target_hashes, self._target_clusters = (
            self._build_target_mapping(domain)
        )
        self._seen_targets = set(map(str, domain["target_chembl_id"]))
        self._seen_molecules = set(map(str, domain["molecule_a_smiles"]))
        self._seen_molecules.update(map(str, domain["molecule_b_smiles"]))
        self._seen_contexts = set(map(str, domain["context_smiles"]))
        self._seen_replacements = set(map(str, domain["undirected_replacement"]))

        self._torch = torch
        self._model = model
        self._graph_encoder = GraphMVPEncoder(graphmvp_checkpoint, freeze=True).eval()
        self._runtime_protein_encoder = RuntimeESM2Encoder(
            Path(__file__).resolve().parents[3] / "models/pretrained/esm2_t12_35M_UR50D"
        )
        self._graph_tokens_by_smiles: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.checkpoint_path = checkpoint
        self.checkpoint_sha256 = _sha256_file(checkpoint)
        self.epoch = int(payload["epoch"])
        self.metrics = dict(payload.get("metrics") or {})
        self.config = config
        supplied_reference = uncertainty_reference or {}
        self.uncertainty_reference = {
            endpoint: tuple(tuple(map(float, point)) for point in supplied_reference.get(endpoint, default))
            for endpoint, default in DEFAULT_SIGMA_QUANTILES.items()
        }
        self.load_seconds = time.perf_counter() - started

    @property
    def status_details(self) -> dict[str, Any]:
        regression = self.metrics.get("regression") or {}
        classification = self.metrics.get("classification_nonconflict") or self.metrics.get("classification") or {}
        probability = self.metrics.get("probability") or {}
        probabilistic = self.metrics.get("probabilistic_regression") or {}
        return {
            "checkpoint_epoch": self.epoch,
            "checkpoint_sha256": self.checkpoint_sha256,
            "target_mapping_count": len(self._target_sequences),
            "supported_target_ids": sorted(self._target_sequences),
            "load_seconds": round(self.load_seconds, 3),
            "validation_metrics": {
                "r2": regression.get("r2"),
                "mae": regression.get("mae"),
                "rmse": regression.get("rmse"),
                "macro_f1": classification.get("macro_f1"),
                "mcc": classification.get("mcc"),
                "ece": probability.get("ece"),
                "coverage_80": probabilistic.get("coverage_80"),
                "coverage_95": probabilistic.get("coverage_95"),
                "mean_sigma": probabilistic.get("mean_standard_deviation"),
            },
            "supported_endpoints": ["Ki", "Kd"],
            "classification_contract": {
                "type": "normal_cdf_five_class",
                "boundaries": list(FIVE_CLASS_BOUNDARIES),
                "class_names": list(ORDINAL_FIVE_CLASS_NAMES),
                "independent_classification_head": False,
            },
            "uncertainty_contract": {
                "aleatoric_sigma_available": True,
                "epistemic_uncertainty_available": False,
                "cold_start_coverage_calibrated": False,
                "score_use": "relative risk triage only",
            },
            "online_sequence_encoding": self._runtime_protein_encoder.ready,
            "online_sequence_encoder": "local-esm2-t12-35M-UR50D",
        }

    def predict(self, request: Mapping[str, Any]) -> dict[str, Any]:
        from bioisostere_pipeline.modeling.m8_data import collate_m8, model_batch_m8
        from bioisostere_pipeline.modeling.m8_topology_cache import derive_fragment_topology

        source = _canonical_smiles(str(request.get("source_smiles") or ""), "源分子")
        destination = _canonical_smiles(str(request.get("destination_smiles") or ""), "候选分子")
        if source == destination:
            raise ValueError("源分子与候选分子相同")
        context = str(request.get("context_smiles") or "").strip()
        source_fragment = str(request.get("source_fragment") or "").strip()
        destination_fragment = str(request.get("destination_fragment") or "").strip()
        if not context or not source_fragment or not destination_fragment:
            raise ValueError("M13 预测必须提供共同 context、源 fragment 和目标 fragment")
        endpoint = str(request.get("standard_type") or "Ki").strip().upper()
        if endpoint not in {"KI", "KD"}:
            raise ValueError("M13 当前只支持 Ki 或 Kd endpoint")
        endpoint_index = 0 if endpoint == "KI" else 1
        endpoint_name = endpoint.title()
        target = str(request.get("target_chembl_id") or "").strip().upper() or None

        with self._lock, self._torch.inference_mode():
            started = time.perf_counter()
            protein_mean, protein_max, sequence_hash, sequence_source, protein_cached = self._protein(
                target, request.get("protein_sequence")
            )
            source_tokens, source_cached = self._graph_tokens(source)
            destination_tokens, destination_cached = self._graph_tokens(destination)
            item = {
                "index": 0,
                "evidence_id": "web-m13-inference",
                "sequence_sha256": sequence_hash,
                "source_tokens": source_tokens,
                "destination_tokens": destination_tokens,
                "source_topology": derive_fragment_topology(source, context, source_fragment),
                "destination_topology": derive_fragment_topology(destination, context, destination_fragment),
                "protein_mean": protein_mean,
                "protein_max": protein_max,
                "endpoint": endpoint_index,
                "delta": 0.0,
                "class_label": 2,
                "class_mask": False,
                "quality_tier": "web-inference",
                "sequence_cluster": self._target_clusters.get(target or "", "web-inference"),
                "target": target or "user-sequence",
            }
            output = self._model(model_batch_m8(collate_m8([item])))
            delta = float(output.regression[0].item())
            log_variance = float(output.log_variance[0].item())
            sigma = math.exp(0.5 * log_variance)
            probability_tensor = output.logits[0].float().softmax(-1)
            probabilities = {
                name: float(probability_tensor[index].item())
                for index, name in enumerate(ORDINAL_FIVE_CLASS_NAMES)
            }
            shared = float(output.regression_shared[0].item())
            residual = float(output.regression_endpoint_residual[0].item())
            latency_ms = (time.perf_counter() - started) * 1000.0

        replacement = str(request.get("undirected_replacement") or "").strip()
        reverse_replacement = f"{destination_fragment}>>{source_fragment}"
        target_seen = bool(target and target in self._seen_targets)
        source_seen = source in self._seen_molecules
        destination_seen = destination in self._seen_molecules
        context_seen = context in self._seen_contexts
        replacement_seen = replacement in self._seen_replacements or reverse_replacement in self._seen_replacements
        if target_seen and source_seen and destination_seen and context_seen:
            domain_status = "in-domain"
            reason_zh = "靶点、两端完整分子和共同 context 均位于 M13 训练输入域。"
        elif target_seen and context_seen and (source_seen or destination_seen or replacement_seen):
            domain_status = "near-domain"
            reason_zh = "靶点与 context 已见，但分子或 replacement 含冷启动成分；仅作有限域辅助判断。"
        else:
            domain_status = "out-of-domain"
            reason_zh = "靶点、蛋白序列、context 或主要化学输入含冷启动成分；数值仅作诊断且不可自动排序。"

        quantile_reference = self.uncertainty_reference[endpoint_name]
        sigma_percentile = _sigma_percentile(sigma, quantile_reference)
        domain_floor = {"in-domain": 0.0, "near-domain": 65.0, "out-of-domain": 90.0}[domain_status]
        decision_risk_score = max(sigma_percentile, domain_floor)
        risk_level = "低" if decision_risk_score < 33 else "中" if decision_risk_score < 67 else "高"
        probability_values = list(probabilities.values())
        entropy = -sum(value * math.log(max(value, 1e-12)) for value in probability_values) / math.log(5.0)
        sorted_probabilities = sorted(probability_values, reverse=True)
        class_margin = sorted_probabilities[0] - sorted_probabilities[1]
        classification_ambiguity_score = 100.0 * (1.0 - class_margin)
        decision_risk_score = max(decision_risk_score, classification_ambiguity_score)
        risk_level = "低" if decision_risk_score < 33 else "中" if decision_risk_score < 67 else "高"
        decrease_probability = probabilities["strong_decrease"] + probabilities["moderate_decrease"]
        increase_probability = probabilities["moderate_increase"] + probabilities["strong_increase"]
        conserved_probability = probabilities["conserved"]
        q80 = 1.2815515655446004 * sigma
        q95 = 1.959963984540054 * sigma
        raw_class = max(probabilities, key=probabilities.get)
        point_estimate_class = five_class_name(delta)
        warnings = [
            "M13 的五级概率与连续值来自同一个端点条件高斯分布，不存在独立分类头。",
            "σ 是单模型学习到的 aleatoric 相对风险特征，不包含 ensemble epistemic uncertainty。",
            "80%/95% 区间在 IID validation 接近名义覆盖，但在 cold test 明显低覆盖，不得解释为个体可信区间或安全保证。",
            "历史同 assay 统计、RDKit 性质和 M13 预测是独立证据层，不能合并为未经验证的综合分数。",
        ]
        if domain_status != "in-domain":
            warnings.insert(0, "当前输入不是完整训练域内样本；决策风险分数已加入冷启动惩罚，禁止自动排序。")
        return {
            "predicted_delta_pactivity": delta,
            "regression_interval": [delta - q80, delta + q80],
            "predictive_intervals": {
                "80": {"lower": delta - q80, "upper": delta + q80, "nominal_coverage": 0.80},
                "95": {"lower": delta - q95, "upper": delta + q95, "nominal_coverage": 0.95},
                "coverage_warning": "cold/OOD 场景覆盖不足；区间仅为模型分布参考带",
            },
            "class_names": list(ORDINAL_FIVE_CLASS_NAMES),
            "class_probabilities": probabilities,
            "five_class_probabilities": probabilities,
            "five_class_labels_zh": FIVE_CLASS_LABELS_ZH,
            "five_class_boundaries": list(FIVE_CLASS_BOUNDARIES),
            "raw_model_class": raw_class,
            "distribution_features": {
                "probability_decrease": decrease_probability,
                "probability_conserved": conserved_probability,
                "probability_increase": increase_probability,
                "probability_meaningful_change": 1.0 - conserved_probability,
                "probability_strong_change": probabilities["strong_decrease"] + probabilities["strong_increase"],
                "direction_probability_margin": increase_probability - decrease_probability,
                "top_class_probability": sorted_probabilities[0],
                "top_two_class_margin": class_margin,
                "normalized_class_entropy": entropy,
                "boundary_ambiguity_score": classification_ambiguity_score / 100.0,
                "point_estimate_class": point_estimate_class,
                "probability_mode_class": raw_class,
                "point_estimate_agrees_with_probability_mode": point_estimate_class == raw_class,
                "distribution_consistency": "continuous value and five-class probabilities share one Gaussian distribution",
            },
            "applicability_domain": {
                "status": domain_status,
                "reason_zh": reason_zh,
                "molecular_distance": 1.0 if source_seen and destination_seen else 0.5 if source_seen or destination_seen else 0.0,
                "sequence_distance": 1.0 if target_seen else 0.0,
                "threshold_version": "m13-limited-domain-policy-v1",
                "index_version": self.checkpoint_sha256[:16],
                "entity_membership": {
                    "target_seen": target_seen,
                    "source_molecule_seen": source_seen,
                    "destination_molecule_seen": destination_seen,
                    "context_seen": context_seen,
                    "replacement_seen": replacement_seen,
                    "source_graphmvp_cached": source_cached,
                    "destination_graphmvp_cached": destination_cached,
                    "protein_esm2_frozen_cached": protein_cached,
                },
            },
            "uncertainty": {
                "standard_deviation": sigma,
                "aleatoric_standard_deviation": sigma,
                "log_variance": log_variance,
                "interval_width": 2.0 * q80,
                "interval_width_80": 2.0 * q80,
                "interval_width_95": 2.0 * q95,
                "aleatoric_uncertainty_score": sigma_percentile,
                "decision_risk_score": decision_risk_score,
                "risk_level_zh": risk_level,
                "score_range": [0, 100],
                "score_method": "maximum of endpoint sigma percentile, five-class ambiguity, and applicability-domain floor",
                "epistemic_uncertainty_available": False,
                "calibrated_individual_coverage": False,
                "method": "m13_heteroscedastic_gaussian_sigma_relative_risk_only",
                "reference_quantiles": [[probability, cutoff] for probability, cutoff in quantile_reference],
            },
            "endpoint_components": {
                "shared_delta": shared,
                "endpoint_residual_delta": residual,
                "standard_type": endpoint_name,
            },
            "sequence_source": sequence_source,
            "standard_type": endpoint_name,
            "context_smiles": context,
            "source_fragment": source_fragment,
            "destination_fragment": destination_fragment,
            "inference_latency_ms": latency_ms,
            "adapter_warnings": warnings,
            "adapter_decision_status": "direction_available",
        }
