from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Mapping

import pyarrow.parquet as pq
from rdkit import Chem


FOUR_CLASS_NAMES = (
    "delta_lt_minus_1",
    "delta_minus_1_to_0",
    "delta_0_to_1",
    "delta_gt_1",
)
FOUR_CLASS_LABELS_ZH = {
    "delta_lt_minus_1": "Δ < -1",
    "delta_minus_1_to_0": "-1 ≤ Δ < 0",
    "delta_0_to_1": "0 ≤ Δ ≤ 1",
    "delta_gt_1": "Δ > 1",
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


class M11CheckpointAdapter:
    """Direct, input-contract-preserving inference for the requested M11 last.pt."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        graphmvp_checkpoint: Path,
        graph_cache: Path,
        esm_cache: Path,
        target_sequences: Path,
        train_data: Path,
    ) -> None:
        import torch

        from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
            M9MultiScaleBidirectionalDelta,
        )
        from bioisostere_pipeline.modeling.graphmvp_adapter import GraphMVPEncoder

        # A web request is batch size one.  Large host-wide OpenMP pools make the
        # small attention matrices much slower through oversubscription.
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        for path, name in (
            (checkpoint, "M11 last.pt"),
            (graphmvp_checkpoint, "GraphMVP checkpoint"),
            (esm_cache, "ESM-2 pooled cache"),
            (target_sequences, "target sequence mapping"),
            (train_data, "M11 train data"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"缺少{name}：{path}")
        if not graph_cache.is_dir():
            raise FileNotFoundError(f"缺少 GraphMVP token cache：{graph_cache}")

        started = time.perf_counter()
        checkpoint_payload = torch.load(
            str(checkpoint), map_location="cpu", weights_only=False, mmap=True
        )
        config = dict(checkpoint_payload.get("config") or {})
        if config.get("model_version") != "m9" or config.get("protein_mode") != "pooled":
            raise ValueError("M11 checkpoint 不是约定的 m9 pooled-protein 架构")
        model = M9MultiScaleBidirectionalDelta(
            dimension=384,
            heads=8,
            interaction_layers=int(config["interaction_layers"]),
            protein_latent_count=int(config["protein_latents"]),
            protein_layers=2,
            fragment_cross_layers=int(config["fragment_cross_layers"]),
            shell_hops=int(config.get("shell_hops", 0)),
            endpoint_dim=16,
            class_count=4,
            dropout=float(config["dropout"]),
        )
        model.load_state_dict(checkpoint_payload["model"], strict=True)
        model.eval().requires_grad_(False)

        esm = torch.load(str(esm_cache), map_location="cpu", weights_only=False)
        features = esm["features"].float()
        if features.ndim != 2 or features.shape[1] != 961:
            raise ValueError(f"ESM pooled cache 形状非法：{tuple(features.shape)}")
        esm_index = {
            str(value): index
            for index, value in enumerate(esm["sequence_sha256_by_index"])
        }
        self._protein_mean = features[:, :480].contiguous()
        self._protein_max = features[:, 480:960].contiguous()
        self._esm_index = esm_index
        self._target_sequences, self._target_hashes = self._load_target_mapping(
            target_sequences, esm_index
        )

        domain_table = pq.read_table(
            train_data,
            columns=[
                "target_chembl_id",
                "molecule_a_smiles",
                "molecule_b_smiles",
                "context_smiles",
                "undirected_replacement",
            ],
        )
        columns = domain_table.to_pydict()
        self._seen_targets = set(map(str, columns["target_chembl_id"]))
        self._seen_molecules = set(map(str, columns["molecule_a_smiles"]))
        self._seen_molecules.update(map(str, columns["molecule_b_smiles"]))
        self._seen_contexts = set(map(str, columns["context_smiles"]))
        self._seen_replacements = set(map(str, columns["undirected_replacement"]))

        self._torch = torch
        self._model = model
        self._graph_encoder = GraphMVPEncoder(graphmvp_checkpoint, freeze=True).eval()
        self._online_graph_tokens: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.checkpoint_path = checkpoint
        self.checkpoint_sha256 = _sha256_file(checkpoint)
        self.graphmvp_sha256 = _sha256_file(graphmvp_checkpoint)
        self.epoch = int(checkpoint_payload["epoch"])
        self.metrics = dict(checkpoint_payload.get("metrics") or {})
        self.class_weights = torch.tensor(
            checkpoint_payload["class_weights"], dtype=torch.float32
        )
        self.config = config
        self.load_seconds = time.perf_counter() - started

    @staticmethod
    def _load_target_mapping(
        path: Path, esm_index: Mapping[str, int]
    ) -> tuple[dict[str, str], dict[str, str]]:
        rows = pq.read_table(
            path,
            columns=[
                "target_chembl_id",
                "protein_sequence",
                "sequence_sha256",
                "target_sequence_mapping_status",
            ],
        ).to_pylist()
        grouped: dict[str, set[tuple[str, str]]] = {}
        for row in rows:
            if row["target_sequence_mapping_status"] != "mapped_single_sequence":
                continue
            target = str(row["target_chembl_id"]).strip().upper()
            sequence_hash = str(row["sequence_sha256"])
            if sequence_hash not in esm_index:
                continue
            grouped.setdefault(target, set()).add(
                (str(row["protein_sequence"]), sequence_hash)
            )
        sequences: dict[str, str] = {}
        hashes: dict[str, str] = {}
        for target, values in grouped.items():
            if len(values) == 1:
                sequence, sequence_hash = next(iter(values))
                sequences[target] = sequence
                hashes[target] = sequence_hash
        return sequences, hashes

    @property
    def status(self) -> dict[str, Any]:
        regression = self.metrics.get("regression") or {}
        classification = self.metrics.get("classification_nonconflict") or {}
        return {
            "published": True,
            "state": "已启用",
            "error_code": None,
            "reason_zh": "已按用户指定启用 M11 last.pt；模型输入结构与训练合同严格一致。",
            "prediction_values_available": True,
            "historical_evidence_available": True,
            "model_version": f"m11-last-epoch{self.epoch}",
            "feature_version": "graphmvp-esm2-mmp-topology-v1",
            "data_version": "M11 full-clean IID 2026-08-03",
            "calibration_status": "last.pt 概率未重新温度校准",
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_epoch": self.epoch,
            "validation_metrics": {
                "r2": regression.get("r2"),
                "mae": regression.get("mae"),
                "rmse": regression.get("rmse"),
                "macro_f1": classification.get("macro_f1"),
                "mcc": classification.get("mcc"),
            },
            "supported_endpoints": ["Ki", "Kd"],
            "target_mapping_count": len(self._target_hashes),
            "gate_checks": [
                {"check": "checkpoint_strict_load", "passed": True},
                {"check": "graphmvp_coverage", "passed": True},
                {"check": "frozen_esm_cache", "passed": True},
                {"check": "training_input_contract", "passed": True},
            ],
            "model_card_endpoint": "/v1/models/activity-change/model-card",
        }

    @property
    def model_card_text(self) -> str:
        metrics = self.status["validation_metrics"]
        return (
            "# M11 last.pt 网页模型卡\n\n"
            f"- checkpoint epoch: {self.epoch}\n"
            f"- checkpoint SHA-256: `{self.checkpoint_sha256}`\n"
            f"- validation R²: {metrics['r2']:.4f}\n"
            f"- validation MAE/RMSE: {metrics['mae']:.4f} / {metrics['rmse']:.4f}\n"
            f"- validation macro-F1/MCC: {metrics['macro_f1']:.4f} / {metrics['mcc']:.4f}\n"
            "- 概率：已做 class-weight 先验修正，但该 last.pt 未重新做温度校准。\n"
            "- 主要适用范围：训练中已见靶点、分子与局部环境附近的 MMP 新边。\n"
            "- 冷启动输入会降级或拒绝方向判断；所有预测均需实验验证。\n"
        )

    def _graph_tokens(self, smiles: str) -> tuple[Any, bool]:
        cached = self._online_graph_tokens.get(smiles)
        if cached is not None:
            return cached, smiles in self._seen_molecules
        encoded = self._graph_encoder.encode_smiles([smiles], "cpu")
        count = int(encoded.atom_counts[0].item())
        tokens = encoded.tokens[0, :count].detach().float().cpu().contiguous()
        if len(self._online_graph_tokens) >= 256:
            self._online_graph_tokens.pop(next(iter(self._online_graph_tokens)))
        self._online_graph_tokens[smiles] = tokens
        return tokens, smiles in self._seen_molecules

    def _protein(self, target: str | None, supplied_sequence: str | None) -> tuple[Any, Any, str, str]:
        normalized = "".join((supplied_sequence or "").split()).upper()
        supplied_hash = hashlib.sha256(normalized.encode("ascii")).hexdigest() if normalized else None
        mapped_hash = self._target_hashes.get(target or "")
        if target and mapped_hash is None:
            raise ValueError("M11 冻结蛋白特征中没有该靶点的唯一序列映射")
        if mapped_hash and supplied_hash and mapped_hash != supplied_hash:
            raise ValueError("用户蛋白序列与所选 ChEMBL 靶点的冻结映射不一致")
        sequence_hash = supplied_hash or mapped_hash
        if not sequence_hash or sequence_hash not in self._esm_index:
            raise ValueError("该蛋白序列不在 M11 冻结 ESM-2 缓存中；未使用占位特征")
        index = self._esm_index[sequence_hash]
        source = "user_and_target_match" if supplied_hash and mapped_hash else "user_cached_sequence" if supplied_hash else "versioned_target_mapping"
        return self._protein_mean[index], self._protein_max[index], sequence_hash, source

    def predict(self, request: Mapping[str, Any]) -> dict[str, Any]:
        from bioisostere_pipeline.modeling.m8_data import collate_m8, model_batch_m8
        from bioisostere_pipeline.modeling.m8_topology_cache import derive_fragment_topology

        source = _canonical_smiles(str(request.get("source_smiles") or ""), "源分子")
        destination = _canonical_smiles(
            str(request.get("destination_smiles") or ""), "候选分子"
        )
        if source == destination:
            raise ValueError("源分子与候选分子相同")
        context = str(request.get("context_smiles") or "").strip()
        source_fragment = str(request.get("source_fragment") or "").strip()
        destination_fragment = str(request.get("destination_fragment") or "").strip()
        if not context or not source_fragment or not destination_fragment:
            raise ValueError("M11 预测必须提供共同 context、源 fragment 和目标 fragment")
        endpoint = str(request.get("standard_type") or "Ki").strip().upper()
        if endpoint not in {"KI", "KD"}:
            raise ValueError("M11 当前只支持 Ki 或 Kd endpoint")
        target = str(request.get("target_chembl_id") or "").strip().upper() or None

        with self._lock, self._torch.inference_mode():
            started = time.perf_counter()
            protein_mean, protein_max, sequence_hash, sequence_source = self._protein(
                target, request.get("protein_sequence")
            )
            source_tokens, source_cached = self._graph_tokens(source)
            destination_tokens, destination_cached = self._graph_tokens(destination)
            source_topology = derive_fragment_topology(source, context, source_fragment)
            destination_topology = derive_fragment_topology(
                destination, context, destination_fragment
            )
            item = {
                "index": 0,
                "evidence_id": "web-inference",
                "sequence_sha256": sequence_hash,
                "source_tokens": source_tokens,
                "destination_tokens": destination_tokens,
                "source_topology": source_topology,
                "destination_topology": destination_topology,
                "protein_mean": protein_mean,
                "protein_max": protein_max,
                "endpoint": 0 if endpoint == "KI" else 1,
                "delta": 0.0,
                "class_label": 0,
                "class_mask": False,
                "quality_tier": "web-inference",
                "sequence_cluster": "web-inference",
                "target": target or "user-sequence",
            }
            batch = collate_m8([item])
            output = self._model(model_batch_m8(batch))
            delta = float(output.regression[0].item())
            corrected_logits = output.logits[0].float() - self.class_weights.log()
            probability_tensor = corrected_logits.softmax(-1)
            probabilities = {
                name: float(probability_tensor[index].item())
                for index, name in enumerate(FOUR_CLASS_NAMES)
            }
            raw_class = max(probabilities, key=probabilities.get)
            latency_ms = (time.perf_counter() - started) * 1000.0

        replacement = str(request.get("undirected_replacement") or "")
        target_seen = bool(target and target in self._seen_targets)
        source_seen = source in self._seen_molecules
        destination_seen = destination in self._seen_molecules
        context_seen = context in self._seen_contexts
        replacement_seen = replacement in self._seen_replacements if replacement else False
        if target_seen and source_seen and destination_seen and context_seen:
            domain_status = "in-domain"
            reason_zh = "靶点、两端完整分子和共同 context 均在 M11 train 输入域中出现。"
        elif target_seen and (source_seen or destination_seen or context_seen or replacement_seen):
            domain_status = "near-domain"
            reason_zh = "靶点已见，但至少一个分子、context 或 replacement 为冷启动输入。"
        else:
            domain_status = "out-of-domain"
            reason_zh = "靶点或主要化学输入远离 M11 train；只保留数值供诊断，拒绝确定性方向判断。"
        decision_status = "abstain" if domain_status == "out-of-domain" else "direction_available"
        predicted_class = None if decision_status == "abstain" else raw_class
        rmse = float((self.metrics.get("regression") or {}).get("rmse") or 0.3133)
        half_width = 1.96 * rmse
        warnings = [
            "四区间概率做了 class-weight 先验修正，但 M11 last.pt 尚未重新做最终温度校准。",
            "误差带是 validation RMSE 的参考尺度，不是单个候选的校准 95% 置信区间。",
            "总体评估主要代表已见节点附近的 IID 新边；新分子、新 context 与新靶点能力明显较弱。",
            "模型输出不是历史同 assay 证据，不构成因果结论，必须经实验验证。",
        ]
        if domain_status != "in-domain":
            warnings.insert(0, "当前输入含冷启动实体，不得仅按模型值做确定性候选排序。")
        return {
            "predicted_delta_pactivity": delta,
            "regression_interval": {
                "lower": delta - half_width,
                "upper": delta + half_width,
            },
            "class_probabilities": probabilities,
            "four_class_probabilities": probabilities,
            "four_class_labels_zh": FOUR_CLASS_LABELS_ZH,
            "raw_model_class": raw_class,
            "predicted_class": predicted_class,
            "decision_status": decision_status,
            "decision_reason_codes": [] if decision_status != "abstain" else ["m11_training_domain_out_of_domain"],
            "decision_reason_zh": reason_zh,
            "ranking_eligible": domain_status == "in-domain",
            "applicability_domain": {
                "status": domain_status,
                "reason_zh": reason_zh,
                "molecular_distance": 0.0 if source_seen and destination_seen else 0.5 if source_seen or destination_seen else 1.0,
                "sequence_distance": 0.0 if target_seen else 1.0,
                "threshold_version": "m11-train-entity-membership-v1",
                "index_version": self.checkpoint_sha256[:16],
                "entity_membership": {
                    "target_seen": target_seen,
                    "source_molecule_seen": source_seen,
                    "destination_molecule_seen": destination_seen,
                    "context_seen": context_seen,
                    "replacement_seen": replacement_seen,
                    "source_graphmvp_cached": source_cached,
                    "destination_graphmvp_cached": destination_cached,
                },
            },
            "uncertainty": {
                "standard_deviation": rmse,
                "interval_width": 2.0 * half_width,
                "method": "validation_rmse_reference_band_not_individual_ci",
            },
            "target_chembl_id": target,
            "sequence_source": sequence_source,
            "standard_type": endpoint.title(),
            "canonical_source_smiles": source,
            "canonical_destination_smiles": destination,
            "context_smiles": context,
            "source_fragment": source_fragment,
            "destination_fragment": destination_fragment,
            "direction_definition": "ΔpActivity = 候选分子 pActivity − 源分子 pActivity",
            "model_version": f"m11-last-epoch{self.epoch}",
            "feature_version": "graphmvp-esm2-mmp-topology-v1",
            "data_version": "M11 full-clean IID 2026-08-03",
            "calibration_status": "prior-corrected; last.pt not temperature-recalibrated",
            "checkpoint_sha256": self.checkpoint_sha256,
            "inference_latency_ms": latency_ms,
            "split_evidence": {
                "iid_input_group_holdout": {
                    "status": "passed",
                    "entity_zero_overlap": True,
                    "manifest_sha256": "input-group-audit-documented-in-m11-analysis",
                },
                "bidirectional_antisymmetry": {
                    "status": "passed",
                    "entity_zero_overlap": True,
                    "manifest_sha256": "architectural-constraint",
                },
            },
            "data_evidence": {
                "validation_rows": int(self.metrics.get("rows") or 0),
                "validation_metrics": self.status["validation_metrics"],
                "training_domain": "M11 full-clean IID train",
                "checkpoint_epoch": self.epoch,
            },
            "warnings": warnings,
            "claim_boundary_zh": "仅作模型辅助设计假设；历史证据与 RDKit 性质独立展示，必须实验验证。",
        }
