"""Manifest-gated M12 endpoint-aware inference for the web application."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from pathlib import Path
from typing import Any, Mapping

import pyarrow.parquet as pq
from rdkit import Chem

from bioisostere_pipeline.modeling.endpoint_tasks import ORDINAL_FIVE_CLASS_NAMES
from .runtime_protein import RuntimeESM2Encoder


FIVE_CLASS_LABELS_ZH = {
    "strong_decrease": "显著降低（Δ < -1）",
    "moderate_decrease": "中度降低（-1 ≤ Δ < -0.3）",
    "conserved": "基本保持（-0.3 ≤ Δ ≤ 0.3）",
    "moderate_increase": "中度提高（0.3 < Δ ≤ 1）",
    "strong_increase": "显著提高（Δ > 1）",
}


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_smiles(value: str, label: str) -> str:
    molecule = Chem.MolFromSmiles(value)
    if molecule is None or molecule.GetNumAtoms() == 0 or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError(f"{label}不是可解析的单组分 SMILES")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


class M12CheckpointAdapter:
    """Load M12 only after its manifest and all serving artifacts were attested.

    Feature construction deliberately matches training: frozen GraphMVP atom
    tokens, frozen pooled ESM-2 features, and deterministic MMP topology.  The
    adapter never fabricates protein features: unseen sequences are encoded by
    the exact local ESM-2 t12/35M model used to build the frozen cache.
    """

    def __init__(
        self,
        *,
        checkpoint: Path,
        graphmvp_checkpoint: Path,
        esm_cache: Path,
        train_data: Path,
        calibration_temperatures: Mapping[str, float],
    ) -> None:
        import torch

        from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
            M12EndpointAwareMultiTaskDelta,
        )
        from bioisostere_pipeline.modeling.graphmvp_adapter import GraphMVPEncoder

        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        for path, name in (
            (checkpoint, "M12 best_joint.pt"),
            (graphmvp_checkpoint, "GraphMVP checkpoint"),
            (esm_cache, "ESM-2 pooled cache"),
            (train_data, "M12 train/domain mapping"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"缺少{name}：{path}")

        started = time.perf_counter()
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
        config = dict(payload.get("config") or {})
        if config.get("model_version") != "m12" or config.get("protein_mode") != "pooled":
            raise ValueError("checkpoint 不是约定的 M12 pooled-protein 架构")
        model = M12EndpointAwareMultiTaskDelta(
            dimension=384,
            heads=8,
            interaction_layers=int(config["interaction_layers"]),
            protein_latent_count=int(config["protein_latents"]),
            protein_layers=2,
            fragment_cross_layers=int(config["fragment_cross_layers"]),
            shell_hops=int(config.get("shell_hops", 2)),
            endpoint_dim=16,
            dropout=float(config["dropout"]),
            predict_log_variance=bool(config.get("predict_log_variance", False)),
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

        class_weights = torch.as_tensor(payload["class_weights"], dtype=torch.float32)
        if tuple(class_weights.shape) != (2, 5):
            raise ValueError(f"M12 class_weights 形状非法：{tuple(class_weights.shape)}")
        temperatures = []
        for endpoint in ("Ki", "Kd"):
            temperature = float(calibration_temperatures.get(endpoint, 0.0))
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError(f"M12 {endpoint} 温度校准值非法")
            temperatures.append(temperature)

        self._torch = torch
        self._model = model
        self._graph_encoder = GraphMVPEncoder(graphmvp_checkpoint, freeze=True).eval()
        self._runtime_protein_encoder = RuntimeESM2Encoder(
            Path(__file__).resolve().parents[3] / "models/pretrained/esm2_t12_35M_UR50D"
        )
        self._graph_tokens_by_smiles: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.class_weights = class_weights
        self.temperatures = torch.tensor(temperatures, dtype=torch.float32)
        self.checkpoint_path = checkpoint
        self.checkpoint_sha256 = _sha256_file(checkpoint)
        self.epoch = int(payload["epoch"])
        self.metrics = dict(payload.get("metrics") or {})
        self.config = config
        self.load_seconds = time.perf_counter() - started

    def _build_target_mapping(
        self, columns: Mapping[str, list[Any]]
    ) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
        grouped: dict[str, set[tuple[str, str, str]]] = {}
        for target, sequence, sequence_hash, cluster in zip(
            columns["target_chembl_id"], columns["protein_sequence"],
            columns["sequence_sha256"], columns["sequence_cluster"], strict=True,
        ):
            target_id = str(target).strip().upper()
            sequence_value = str(sequence or "").strip().upper()
            hash_value = str(sequence_hash or "")
            if not target_id or not sequence_value or hash_value not in self._esm_index:
                continue
            grouped.setdefault(target_id, set()).add(
                (sequence_value, hash_value, str(cluster or ""))
            )
        sequences: dict[str, str] = {}
        hashes: dict[str, str] = {}
        clusters: dict[str, str] = {}
        for target, values in grouped.items():
            unique_pairs = {(sequence, sequence_hash) for sequence, sequence_hash, _ in values}
            if len(unique_pairs) != 1:
                continue
            sequence, sequence_hash = next(iter(unique_pairs))
            sequences[target] = sequence
            hashes[target] = sequence_hash
            clusters[target] = sorted(cluster for _, _, cluster in values if cluster)[0] if any(
                cluster for _, _, cluster in values
            ) else ""
        if not sequences:
            raise ValueError("M12 train/domain artifact 中没有可服务的唯一 target→sequence 映射")
        return sequences, hashes, clusters

    @property
    def target_sequences(self) -> dict[str, str]:
        return dict(self._target_sequences)

    @property
    def cached_sequence_hashes(self) -> set[str]:
        return set(self._esm_index)

    @property
    def status_details(self) -> dict[str, Any]:
        regression = self.metrics.get("regression") or {}
        classification = self.metrics.get("classification_nonconflict") or self.metrics.get("classification") or {}
        return {
            "checkpoint_epoch": self.epoch,
            "checkpoint_sha256": self.checkpoint_sha256,
            "target_mapping_count": len(self._target_sequences),
            "supported_target_ids": sorted(self._target_sequences),
            "load_seconds": round(self.load_seconds, 3),
            "validation_metrics": {
                "r2": regression.get("r2"), "mae": regression.get("mae"),
                "rmse": regression.get("rmse"),
                "macro_f1": classification.get("macro_f1"), "mcc": classification.get("mcc"),
            },
            "supported_endpoints": ["Ki", "Kd"],
            "online_sequence_encoding": self._runtime_protein_encoder.ready,
            "online_sequence_encoder": "local-esm2-t12-35M-UR50D",
        }

    def _graph_tokens(self, smiles: str) -> tuple[Any, bool]:
        cached = self._graph_tokens_by_smiles.get(smiles)
        if cached is None:
            encoded = self._graph_encoder.encode_smiles([smiles], "cpu")
            count = int(encoded.atom_counts[0].item())
            cached = encoded.tokens[0, :count].detach().float().cpu().contiguous()
            if len(self._graph_tokens_by_smiles) >= 256:
                self._graph_tokens_by_smiles.pop(next(iter(self._graph_tokens_by_smiles)))
            self._graph_tokens_by_smiles[smiles] = cached
        return cached, smiles in self._seen_molecules

    def _protein(
        self, target: str | None, supplied_sequence: str | None
    ) -> tuple[Any, Any, str, str, bool]:
        supplied = "".join((supplied_sequence or "").split()).upper()
        supplied_hash = hashlib.sha256(supplied.encode("ascii")).hexdigest() if supplied else None
        mapped_hash = self._target_hashes.get(target or "")
        sequence_hash = supplied_hash or mapped_hash
        if not sequence_hash:
            raise ValueError("该靶点没有发布序列；请先自动解析并选择一条蛋白序列")
        index = self._esm_index.get(sequence_hash)
        if index is not None:
            source = (
                "selected_sequence_and_release_match" if supplied_hash and mapped_hash == supplied_hash else
                "selected_sequence_in_frozen_cache" if supplied_hash else "versioned_target_mapping"
            )
            return (
                self._protein_mean[index], self._protein_max[index], sequence_hash, source, True
            )
        if not supplied:
            raise ValueError("该靶点没有可用序列；请先自动解析并选择一条蛋白序列")
        mean, maximum = self._runtime_protein_encoder.encode(supplied, sequence_hash)
        return mean, maximum, sequence_hash, "selected_sequence_online_esm2", False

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
            raise ValueError("M12 预测必须提供共同 context、源 fragment 和目标 fragment")
        endpoint = str(request.get("standard_type") or "Ki").strip().upper()
        if endpoint not in {"KI", "KD"}:
            raise ValueError("M12 当前只支持 Ki 或 Kd endpoint")
        endpoint_index = 0 if endpoint == "KI" else 1
        target = str(request.get("target_chembl_id") or "").strip().upper() or None

        with self._lock, self._torch.inference_mode():
            started = time.perf_counter()
            protein_mean, protein_max, sequence_hash, sequence_source, protein_cached = self._protein(
                target, request.get("protein_sequence")
            )
            source_tokens, source_cached = self._graph_tokens(source)
            destination_tokens, destination_cached = self._graph_tokens(destination)
            item = {
                "index": 0, "evidence_id": "web-m12-inference",
                "sequence_sha256": sequence_hash,
                "source_tokens": source_tokens, "destination_tokens": destination_tokens,
                "source_topology": derive_fragment_topology(source, context, source_fragment),
                "destination_topology": derive_fragment_topology(destination, context, destination_fragment),
                "protein_mean": protein_mean, "protein_max": protein_max,
                "endpoint": endpoint_index, "delta": 0.0, "class_label": 0,
                "class_mask": False, "quality_tier": "web-inference",
                "sequence_cluster": self._target_clusters.get(target or "", "web-inference"),
                "target": target or "user-sequence",
            }
            output = self._model(model_batch_m8(collate_m8([item])))
            delta = float(output.regression[0].item())
            corrected_logits = output.logits[0].float() - self.class_weights[endpoint_index].log()
            calibrated_logits = corrected_logits / self.temperatures[endpoint_index]
            probability_tensor = calibrated_logits.softmax(-1)
            probabilities = {
                name: float(probability_tensor[index].item())
                for index, name in enumerate(ORDINAL_FIVE_CLASS_NAMES)
            }
            shared = float(output.regression_shared[0].item()) if output.regression_shared is not None else None
            residual = (
                float(output.regression_endpoint_residual[0].item())
                if output.regression_endpoint_residual is not None else None
            )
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
            reason_zh = "靶点、两端完整分子和共同 context 均位于 M12 训练输入域。"
        elif target_seen and context_seen and (source_seen or destination_seen or replacement_seen):
            domain_status = "near-domain"
            reason_zh = "靶点与 context 已见，但分子或 replacement 含冷启动成分；仅作研究预览。"
        else:
            domain_status = "out-of-domain"
            reason_zh = "靶点、蛋白序列、context 或主要化学输入含冷启动成分；返回研究预览结果并标记为不可自动排序。"
        raw_class = max(probabilities, key=probabilities.get)
        decision_status = "direction_available"
        endpoint_metrics = ((self.metrics.get("endpoints") or {}).get(endpoint.title()) or {}).get("regression") or {}
        rmse = float(endpoint_metrics.get("rmse") or (self.metrics.get("regression") or {}).get("rmse") or 0.3820)
        half_width = 1.96 * rmse
        warnings = [
            "M12 仅以研究预览方式服务；冷启动序列可以输出，但不得自动进入候选排序。",
            "误差带是 validation RMSE 参考尺度，不是单个候选的校准 95% 置信区间。",
            "五级概率已做 endpoint class-prior 修正与 Ki/Kd 独立温度校准。",
            "模型输出不是历史同 assay 证据，不构成因果结论，必须经实验验证。",
        ]
        if domain_status != "in-domain":
            warnings.insert(0, "当前输入并非完整训练域内样本，不得仅按模型值做确定性排序。")
        return {
            "predicted_delta_pactivity": delta,
            "regression_interval": [delta - half_width, delta + half_width],
            "class_names": list(ORDINAL_FIVE_CLASS_NAMES),
            "class_probabilities": probabilities,
            "five_class_probabilities": probabilities,
            "five_class_labels_zh": FIVE_CLASS_LABELS_ZH,
            "raw_model_class": raw_class,
            "applicability_domain": {
                "status": domain_status, "reason_zh": reason_zh,
                # Legacy public field names are retained, but the serving
                # contract defines them as membership scores (1=seen, 0=cold).
                "molecular_distance": 1.0 if source_seen and destination_seen else 0.5 if source_seen or destination_seen else 0.0,
                "sequence_distance": 1.0 if target_seen else 0.0,
                "threshold_version": "m12-limited-domain-policy-v1",
                "index_version": self.checkpoint_sha256[:16],
                "entity_membership": {
                    "target_seen": target_seen, "source_molecule_seen": source_seen,
                    "destination_molecule_seen": destination_seen, "context_seen": context_seen,
                    "replacement_seen": replacement_seen,
                    "source_graphmvp_cached": source_cached,
                    "destination_graphmvp_cached": destination_cached,
                    "protein_esm2_frozen_cached": protein_cached,
                },
            },
            "uncertainty": {
                "standard_deviation": rmse, "interval_width": 2.0 * half_width,
                "method": "endpoint_validation_rmse_reference_band_not_individual_ci",
            },
            "endpoint_components": {
                "shared_delta": shared, "endpoint_residual_delta": residual,
                "standard_type": endpoint.title(),
            },
            "sequence_source": sequence_source,
            "standard_type": endpoint.title(),
            "context_smiles": context,
            "source_fragment": source_fragment,
            "destination_fragment": destination_fragment,
            "inference_latency_ms": latency_ms,
            "adapter_warnings": warnings,
            "adapter_decision_status": decision_status,
        }
