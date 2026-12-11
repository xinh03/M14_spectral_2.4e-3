#!/usr/bin/env python3
"""训练 M8/M9/M12/M13 双向分子—蛋白—fragment 模型。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from train_m7_graphmvp_cross_attention import (
    FOUR_CLASS_NAMES,
    M7Dataset,
    compute_metrics,
    device_batch,
    write_epoch_sampler,
)
from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    M8BidirectionalMoleculeFragmentDelta,
    M9MultiScaleBidirectionalDelta,
    M12EndpointAwareMultiTaskDelta,
    M13ProbabilisticEndpointDelta,
    initialize_m8_from_m7,
    initialize_m9_from_m8,
    initialize_m12_from_m9,
    initialize_m13_from_m12,
    initialize_m13_from_m13,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.optimizers import build_optimizer
from bioisostere_pipeline.modeling.endpoint_tasks import (
    ENDPOINT_NAMES,
    ORDINAL_FIVE_CLASS_NAMES,
    ORDINAL_FIVE_SWAP_PERMUTATION,
    endpoint_balanced_classification_loss,
    endpoint_balanced_decoupled_mean_scale_loss,
    endpoint_balanced_gaussian_nll_loss,
    endpoint_balanced_huber_loss,
    gaussian_predictive_metrics,
    ordinal_five_class,
    ordinal_five_classes,
)
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.m12_lifecycle import (
    assert_m12_checkpoint_allowed,
    assert_m12_development_paths,
)
from bioisostere_pipeline.modeling.metrics import (
    ordinal_classification_metrics,
    probabilistic_classification_metrics,
    regression_metrics,
)
from bioisostere_pipeline.modeling.m7_protein_cache import ESMResidueTokenCache
from bioisostere_pipeline.modeling.m8_data import (
    MutableIndexSampler,
    attach_m8_topology,
    collate_m8,
    compress_residue_tokens,
    model_batch_m8,
    select_pocket_residue_tokens,
    swap_model_batch_m8,
)
from bioisostere_pipeline.modeling.three_di_bridge.data import (
    IGNORE_3DI,
    unpack_expected_3di,
    unpack_keyness_labels,
    unpack_keyness_scores,
)
from bioisostere_pipeline.modeling.three_di_bridge.features import (
    compress_binary_labels,
    compress_pair,
    compress_scores,
)


FROZEN_DATA_HASHES = {
    "S300k.parquet": "4e118639dd4aae11bb1950d8933a1b21ce6ec2ff18129dbaee444b8728cedde2",
    "inner_validation.parquet": "75a5575275c8b2a3f945e66c5e70ae5b57c6464e172b35e810114ae15bcc685d",
    "iid_train.parquet": "43b881d314f631ae03bd5883a68ad0f43a649460d2a4d37e3d517b18b259f5a9",
    "iid_validation.parquet": "4d1483ad5dfb4d3b1076e3168b5b839e241987b8bce3a85cbe48199138226cfa",
    "iid_train_clean.parquet": "4f095f38c0eac6aa424797c3bbd216bbb4bea3dcb51b767e6523dd55de2699ff",
}

_PRECOMPUTED_RESIDUE_TOKENS: dict[str, dict[str, Tensor]] = {}


def sequence_cluster_inverse_sqrt_weights(
    clusters: list[str] | np.ndarray,
    *,
    minimum: float = 0.25,
    maximum: float = 4.0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Return row weights that reduce domination by large sequence clusters."""
    values = np.asarray(clusters, dtype=object)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("sequence clusters must be a non-empty one-dimensional array")
    if not 0 < minimum <= 1.0 <= maximum:
        raise ValueError("sequence cluster weight bounds must bracket 1")
    unique, inverse, counts = np.unique(values.astype(str), return_inverse=True, return_counts=True)
    median_count = float(np.median(counts))
    group_weights = np.sqrt(median_count / counts.astype(np.float64))
    group_weights = np.clip(group_weights, minimum, maximum)
    row_weights = group_weights[inverse]
    row_weights /= row_weights.mean()
    return row_weights.astype(np.float32), {
        "clusters": int(len(unique)),
        "median_cluster_rows": median_count,
        "minimum_normalized_row_weight": float(row_weights.min()),
        "maximum_normalized_row_weight": float(row_weights.max()),
        "effective_sample_size": float(row_weights.sum() ** 2 / np.square(row_weights).sum()),
    }


def model_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


_PSICHIC_PAIR_ENVS: dict[str, lmdb.Environment] = {}


def open_psichic_pair_env(path: Path) -> lmdb.Environment:
    """Share one read-only LMDB env between train/validation datasets.

    ``lmdb`` refuses to open the same environment twice in one process.  B2
    needs the identical pair cache for both train and validation, so cache the
    read-only environment at module level.  DataLoader workers inherit it by
    fork; all access is read-only.
    """
    key = str(Path(path).resolve())
    env = _PSICHIC_PAIR_ENVS.get(key)
    if env is None:
        env = lmdb.open(key, readonly=True, lock=False, readahead=False)
        _PSICHIC_PAIR_ENVS[key] = env
    return env


class M8Dataset(M7Dataset):
    def __init__(
        self,
        parquet_path: Path,
        esm_cache_path: Path,
        graph_cache_path: Path,
        topology_cache_path: Path,
        *,
        protein_mode: str = "pooled",
        protein_residue_cache_path: Path | None = None,
        protein_pocket_map_path: Path | None = None,
        protein_pocket_contact_map_path: Path | None = None,
        protein_expected_3di_cache_path: Path | None = None,
        protein_keyness_label_cache_path: Path | None = None,
        protein_keyness_score_cache_path: Path | None = None,
        protein_max_residues: int = 128,
        sequence_cluster_weighting: bool = False,
        pocket_phys_path: Path | None = None,
        psichic_region_cache_path: Path | None = None,
        psichic_pair_cache_path: Path | None = None,
    ):
        requested_protein_mode = protein_mode
        # residue 模式由本类按唯一序列预计算压缩 token；基类保持 pooled，避免
        # __getitem__ 对每条 evidence 重复读取完整 LMDB residue 数组。
        super().__init__(
            parquet_path,
            esm_cache_path,
            graph_cache_path,
            protein_mode="pooled",
            protein_residue_cache_path=None,
        )
        self.pocket_phys_by_evidence: dict[str, np.ndarray] | None = None
        if pocket_phys_path is not None:
            pocket_table = pq.read_table(
                Path(pocket_phys_path),
                columns=["evidence_id"] + [f"p{index}" for index in range(12)],
            )
            pocket_ids = pocket_table["evidence_id"].to_pylist()
            pocket_columns = [
                np.asarray(pocket_table[f"p{index}"].to_pylist(), dtype=np.float32)
                for index in range(12)
            ]
            pocket_matrix = np.stack(pocket_columns, axis=1)
            self.pocket_phys_by_evidence = {
                str(evidence_id): pocket_matrix[row]
                for row, evidence_id in enumerate(pocket_ids)
            }
        self.m8_protein_mode = requested_protein_mode
        self.precomputed_residue_tokens: dict[str, Tensor] | None = None
        if requested_protein_mode not in {
            "pooled",
            "residue",
            "pocket",
            "pocket_contact",
            "3di_bridge",
            "psichic_regions",
        }:
            raise ValueError(
                "protein_mode 只能为 pooled/residue/pocket/pocket_contact/"
                "3di_bridge/psichic_regions"
            )
        self.psichic_region_by_sequence: dict[str, dict[str, Any]] | None = None
        self.psichic_pair_env: lmdb.Environment | None = None
        if requested_protein_mode == "psichic_regions":
            if psichic_region_cache_path is None:
                raise ValueError("psichic_regions 需要 --psichic-region-cache")
            sequence_hashes = sorted(set(map(str, self.columns["sequence_sha256"])))
            self.psichic_region_by_sequence = {}
            for sequence_sha256 in sequence_hashes:
                path = Path(psichic_region_cache_path).resolve() / f"{sequence_sha256}.pt"
                if not path.exists():
                    raise FileNotFoundError(path)
                self.psichic_region_by_sequence[sequence_sha256] = torch.load(
                    path, map_location="cpu", weights_only=False
                )
            if psichic_pair_cache_path is not None:
                self.psichic_pair_env = open_psichic_pair_env(
                    psichic_pair_cache_path
                )
            # Canonicalise each unique raw SMILES once, not once per row/epoch.
            self.psichic_smiles_hash: dict[str, str] = {}
            for column in ("molecule_a_smiles", "molecule_b_smiles"):
                for value in set(map(str, self.columns[column])):
                    canonical = self._canonical_smiles(value)
                    if canonical is not None:
                        self.psichic_smiles_hash[value] = hashlib.sha256(
                            canonical.encode()
                        ).hexdigest()
        self.pocket_available_by_sequence: dict[str, bool] | None = None
        self.pocket_tokens_by_sequence: dict[str, Tensor] | None = None
        self.pocket_mask_by_sequence: dict[str, Tensor] | None = None
        self.pocket_contact_by_sequence: dict[str, Tensor] | None = None
        if requested_protein_mode in {"residue", "pocket", "pocket_contact"}:
            if protein_residue_cache_path is None:
                raise ValueError("residue/pocket 模式必须提供 protein_residue_cache_path")
            pocket_indices: dict[str, list[int]] = {}
            pocket_contact_bins: dict[str, list[int]] = {}
            if requested_protein_mode == "pocket":
                if protein_pocket_map_path is None:
                    raise ValueError("pocket 模式必须提供 protein_pocket_map_path")
                mapping = pq.read_table(
                    protein_pocket_map_path.resolve(),
                    columns=[
                        "sequence_sha256",
                        "pocket_available",
                        "pocket_residue_indices",
                    ],
                ).to_pylist()
                for row in mapping:
                    if not row["pocket_available"]:
                        continue
                    pocket_indices.setdefault(str(row["sequence_sha256"]), []).extend(
                        map(int, row["pocket_residue_indices"])
                    )
            elif requested_protein_mode == "pocket_contact":
                if protein_pocket_contact_map_path is None:
                    raise ValueError(
                        "pocket_contact 模式必须提供 protein_pocket_contact_map_path"
                    )
                mapping = pq.read_table(
                    protein_pocket_contact_map_path.resolve(),
                    columns=[
                        "sequence_sha256",
                        "pocket_residue_indices",
                        "contact_bins",
                        "p2rank_available",
                    ],
                ).to_pylist()
                for row in mapping:
                    if not row["p2rank_available"]:
                        continue
                    indices = list(map(int, row["pocket_residue_indices"]))
                    if len(indices) < 3:
                        continue
                    sequence_sha256 = str(row["sequence_sha256"])
                    pocket_indices[sequence_sha256] = indices
                    pocket_contact_bins[sequence_sha256] = list(
                        map(int, row["contact_bins"])
                    )
            cache_key = "|".join(
                [
                    str(protein_residue_cache_path.resolve()),
                    requested_protein_mode,
                    str(protein_pocket_map_path.resolve())
                    if protein_pocket_map_path is not None
                    else "none",
                    str(protein_pocket_contact_map_path.resolve())
                    if protein_pocket_contact_map_path is not None
                    else "none",
                ]
            )
            shared = _PRECOMPUTED_RESIDUE_TOKENS.setdefault(cache_key, {})
            unique_sequences = sorted(set(map(str, self.columns["sequence_sha256"])))
            available = {
                sequence: len(pocket_indices.get(sequence, [])) >= 3
                for sequence in unique_sequences
            }
            if requested_protein_mode == "pocket_contact":
                self.pocket_tokens_by_sequence = {}
                self.pocket_mask_by_sequence = {}
                self.pocket_contact_by_sequence = {}
                with ESMResidueTokenCache(
                    str(protein_residue_cache_path.resolve()), readonly=True
                ) as residue_cache:
                    for sequence_sha256 in unique_sequences:
                        tokens = residue_cache.get(sequence_sha256)
                        shared[sequence_sha256] = compress_residue_tokens(
                            tokens, maximum=128
                        )
                        indices = pocket_indices.get(sequence_sha256, [])
                        valid = [
                            index
                            for index in indices
                            if 1 <= index <= tokens.shape[0]
                        ]
                        if available[sequence_sha256] and len(valid) == len(indices):
                            pocket_tokens = tokens[[index - 1 for index in valid]]
                            bins = pocket_contact_bins.get(sequence_sha256, [])
                            if len(bins) == len(valid) * len(valid):
                                contact = torch.tensor(
                                    bins, dtype=torch.long
                                ).reshape(len(valid), len(valid))
                            else:
                                contact = torch.zeros(
                                    (len(valid), len(valid)), dtype=torch.long
                                )
                            self.pocket_tokens_by_sequence[sequence_sha256] = pocket_tokens
                            self.pocket_mask_by_sequence[sequence_sha256] = torch.ones(
                                len(valid), dtype=torch.bool
                            )
                            self.pocket_contact_by_sequence[sequence_sha256] = contact
                        else:
                            self.pocket_tokens_by_sequence[sequence_sha256] = tokens[:1]
                            self.pocket_mask_by_sequence[sequence_sha256] = torch.ones(
                                1, dtype=torch.bool
                            )
                            self.pocket_contact_by_sequence[sequence_sha256] = torch.zeros(
                                (1, 1), dtype=torch.long
                            )
                            available[sequence_sha256] = False
            else:
                missing_sequences = [
                    value for value in unique_sequences if value not in shared
                ]
                if missing_sequences:
                    with ESMResidueTokenCache(
                        str(protein_residue_cache_path.resolve()), readonly=True
                    ) as residue_cache:
                        for sequence_sha256 in missing_sequences:
                            tokens = residue_cache.get(sequence_sha256)
                            shared[sequence_sha256] = (
                                select_pocket_residue_tokens(
                                    tokens,
                                    sorted(pocket_indices[sequence_sha256]),
                                    radius=2,
                                    maximum=64,
                                )
                                if available[sequence_sha256]
                                else compress_residue_tokens(tokens, maximum=128)
                            )
            self.precomputed_residue_tokens = shared
            self.pocket_available_by_sequence = available
        if requested_protein_mode == "3di_bridge":
            if protein_residue_cache_path is None:
                raise ValueError("3di_bridge 模式必须提供 protein_residue_cache_path")
            if protein_expected_3di_cache_path is None:
                raise ValueError("3di_bridge 模式必须提供 protein_expected_3di_cache_path")
            if protein_max_residues < 2:
                raise ValueError("protein_max_residues 必须至少为 2")
            cache_key = "|".join(
                [
                    "3di_bridge",
                    str(protein_residue_cache_path.resolve()),
                    str(protein_expected_3di_cache_path.resolve()),
                    str(protein_keyness_label_cache_path.resolve())
                    if protein_keyness_label_cache_path is not None
                    else "none",
                    str(protein_keyness_score_cache_path.resolve())
                    if protein_keyness_score_cache_path is not None
                    else "none",
                    str(protein_max_residues),
                ]
            )
            shared = _PRECOMPUTED_RESIDUE_TOKENS.setdefault(cache_key, {})
            unique_sequences = sorted(set(map(str, self.columns["sequence_sha256"])))
            missing = [sha for sha in unique_sequences if sha not in shared]
            if missing:
                expected_environment = lmdb.open(
                    str(protein_expected_3di_cache_path.resolve()),
                    readonly=True,
                    lock=False,
                    readahead=False,
                )
                label_environment = (
                    lmdb.open(
                        str(protein_keyness_label_cache_path.resolve()),
                        readonly=True,
                        lock=False,
                        readahead=False,
                    )
                    if protein_keyness_label_cache_path is not None
                    else None
                )
                score_environment = (
                    lmdb.open(
                        str(protein_keyness_score_cache_path.resolve()),
                        readonly=True,
                        lock=False,
                        readahead=False,
                    )
                    if protein_keyness_score_cache_path is not None
                    else None
                )
                try:
                    with ESMResidueTokenCache(
                        str(protein_residue_cache_path.resolve()), readonly=True
                    ) as residue_cache:
                        for sequence_sha256 in missing:
                            esm = residue_cache.get(sequence_sha256).numpy()
                            with expected_environment.begin() as transaction:
                                payload = transaction.get(sequence_sha256.encode("ascii"))
                            if payload is None:
                                raise KeyError(
                                    f"expected 3Di cache 缺少：{sequence_sha256}"
                                )
                            expected = unpack_expected_3di(payload)
                            if expected.shape[0] != esm.shape[0]:
                                raise ValueError(
                                    "expected 3Di 与 ESM 序列长度不一致："
                                    f"{expected.shape[0]} != {esm.shape[0]}"
                                )
                            esm_compressed, expected_compressed = compress_pair(
                                esm, expected, maximum=protein_max_residues
                            )
                            labels = np.full(esm.shape[0], IGNORE_3DI, dtype=np.uint8)
                            if label_environment is not None:
                                with label_environment.begin() as transaction:
                                    payload = transaction.get(sequence_sha256.encode("ascii"))
                                if payload is not None:
                                    labels, _ = unpack_keyness_labels(payload)
                                    if labels.shape[0] != esm.shape[0]:
                                        raise ValueError(
                                            "keyness label 与 ESM 序列长度不一致"
                                        )
                            keyness_target, keyness_annotated = compress_binary_labels(
                                labels, maximum=protein_max_residues
                            )
                            scores = np.zeros(esm.shape[0], dtype=np.float32)
                            if score_environment is not None:
                                with score_environment.begin() as transaction:
                                    payload = transaction.get(sequence_sha256.encode("ascii"))
                                if payload is not None:
                                    scores = unpack_keyness_scores(payload)
                                    if scores.shape[0] != esm.shape[0]:
                                        raise ValueError(
                                            "keyness score 与 ESM 序列长度不一致"
                                        )
                            scores_compressed = compress_scores(
                                scores, maximum=protein_max_residues
                            )
                            shared[sequence_sha256] = (
                                torch.from_numpy(esm_compressed).to(torch.float16),
                                torch.from_numpy(expected_compressed).to(torch.float16),
                                torch.from_numpy(keyness_target.astype(np.uint8)),
                                torch.from_numpy(keyness_annotated.astype(np.bool_)),
                                torch.from_numpy(scores_compressed).to(torch.float16),
                            )
                finally:
                    expected_environment.close()
                    if label_environment is not None:
                        label_environment.close()
                    if score_environment is not None:
                        score_environment.close()
            self.precomputed_residue_tokens = shared
            self.pocket_available_by_sequence = None
        reliability = pq.read_table(
            parquet_path,
            columns=[
                "assay_count",
                "delta_std",
                "min_n_a",
                "min_n_b",
                "min_conf_a",
                "min_conf_b",
                "quality_tier",
            ],
        ).to_pydict()
        assay_count = np.asarray(reliability["assay_count"], dtype=np.float32)
        delta_std = np.asarray(
            [0.0 if value is None else value for value in reliability["delta_std"]],
            dtype=np.float32,
        )
        minimum_n = np.minimum(
            np.asarray(reliability["min_n_a"], dtype=np.float32),
            np.asarray(reliability["min_n_b"], dtype=np.float32),
        )
        minimum_confidence = np.minimum(
            np.asarray(reliability["min_conf_a"], dtype=np.float32),
            np.asarray(reliability["min_conf_b"], dtype=np.float32),
        )
        tier1 = np.asarray(reliability["quality_tier"], dtype=object) == "Tier1_internal"
        weights = np.ones(len(self), dtype=np.float32)
        weights *= np.where(tier1, 1.25, 1.0)
        weights *= np.where(assay_count > 1, 1.15, 1.0)
        weights *= np.where(minimum_n >= 2, 1.10, 0.85)
        weights *= np.where(minimum_confidence >= 9, 1.0, 0.85)
        weights *= 1.0 / (1.0 + np.square(delta_std / 0.5))
        weights = np.clip(weights, 0.35, 2.0)
        self.sequence_cluster_weighting_audit: dict[str, float | int] | None = None
        if sequence_cluster_weighting:
            group_weights, self.sequence_cluster_weighting_audit = (
                sequence_cluster_inverse_sqrt_weights(
                    np.asarray(self.columns["sequence_cluster"], dtype=object)
                )
            )
            weights *= group_weights
        self.sample_weights = weights / weights.mean()
        self.topology_cache_path = str(topology_cache_path.resolve())

    @staticmethod
    def _canonical_smiles(value: str) -> str | None:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(str(value))
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=True)

    def _psichic_key(self, sequence_sha256: str, smiles: str) -> str | None:
        hashed = self.psichic_smiles_hash.get(str(smiles))
        if hashed is None:
            canonical = self._canonical_smiles(smiles)
            if canonical is None:
                return None
            hashed = hashlib.sha256(canonical.encode()).hexdigest()
        return f"{sequence_sha256}|{hashed}"

    def _psichic_get(self, key: str | None) -> dict[str, Any] | None:
        if not key or self.psichic_pair_env is None:
            return None
        with self.psichic_pair_env.begin() as txn:
            value = txn.get(key.encode())
        if value is None:
            return None
        return torch.load(io.BytesIO(value), map_location="cpu", weights_only=False)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        if self.m8_protein_mode in {"residue", "pocket", "pocket_contact"}:
            sequence_sha256 = str(self.columns["sequence_sha256"][index])
            item.pop("protein_mean", None)
            item.pop("protein_max", None)
            item["protein_residue_tokens"] = self.precomputed_residue_tokens[
                sequence_sha256
            ]
            if self.m8_protein_mode == "pocket":
                item["protein_pocket_available"] = self.pocket_available_by_sequence[
                    sequence_sha256
                ]
            elif self.m8_protein_mode == "pocket_contact":
                item["pocket_tokens"] = self.pocket_tokens_by_sequence[sequence_sha256]
                item["pocket_mask"] = self.pocket_mask_by_sequence[sequence_sha256]
                item["pocket_contact"] = self.pocket_contact_by_sequence[sequence_sha256]
                item["pocket_available"] = self.pocket_available_by_sequence[
                    sequence_sha256
                ]
        elif self.m8_protein_mode == "psichic_regions":
            sequence_sha256 = str(self.columns["sequence_sha256"][index])
            item.pop("protein_mean", None)
            item.pop("protein_max", None)
            region = self.psichic_region_by_sequence[sequence_sha256]
            item["protein_residue_tokens"] = region["tokens"]
            item["protein_tokens_precompressed"] = True
            for side, column in (
                ("a", "molecule_a_smiles"),
                ("b", "molecule_b_smiles"),
            ):
                key = self._psichic_key(sequence_sha256, self.columns[column][index])
                payload = self._psichic_get(key)
                if payload is None:
                    item[f"psichic_prot_{side}"] = torch.zeros(
                        200, dtype=torch.float32
                    )
                    item[f"psichic_fp_{side}"] = torch.zeros(400, dtype=torch.float32)
                    item[f"psichic_available_{side}"] = torch.tensor(False)
                else:
                    item[f"psichic_prot_{side}"] = payload["prot_feature"].float()
                    item[f"psichic_fp_{side}"] = payload[
                        "interaction_fingerprint"
                    ].float()
                    item[f"psichic_available_{side}"] = torch.tensor(True)
        elif self.m8_protein_mode == "3di_bridge":
            sequence_sha256 = str(self.columns["sequence_sha256"][index])
            item.pop("protein_mean", None)
            item.pop("protein_max", None)
            (
                esm_tokens,
                expected_tokens,
                keyness_labels,
                keyness_mask,
                keyness_scores,
            ) = self.precomputed_residue_tokens[sequence_sha256]
            item["protein_residue_tokens"] = esm_tokens
            item["protein_expected_3di_tokens"] = expected_tokens
            item["protein_keyness"] = keyness_scores
            item["keyness_labels"] = keyness_labels
            item["keyness_mask"] = keyness_mask
            item["protein_tokens_precompressed"] = True
        if self.pocket_phys_by_evidence is not None:
            item["pocket_phys"] = self.pocket_phys_by_evidence.get(
                str(item["evidence_id"]), np.zeros(12, dtype=np.float32)
            )
        item["sample_weight"] = float(self.sample_weights[index])
        # Δ=0 换向后仍为 0，但四分类置换会把 [0,1] 类映到 [-1,0) 类，
        # 是数学上不可满足的边界监督。保留其回归标签，仅屏蔽分类损失。
        item["class_mask"] = bool(item["class_mask"] and item["delta"] != 0.0)
        return attach_m8_topology(
            item,
            topology_cache_path=self.topology_cache_path,
            source_parent=str(self.columns["molecule_a_smiles"][index]),
            destination_parent=str(self.columns["molecule_b_smiles"][index]),
        )


class M12Dataset(M8Dataset):
    """不改写冻结 Parquet，在读取时生成 M12 对称五级标签。"""

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        item["class_label"] = ordinal_five_class(item["delta"])
        # 新五级标签把精确 0 置于方向闭包固定点。新冲突字段尚未从
        # 聚合前证据生成前，保守沿用旧 four_class_conflict 屏蔽规则。
        item["class_mask"] = not bool(self.columns["four_class_conflict"][index])
        return item


class HopMorganDataset(torch.utils.data.Dataset):
    """Attach V5 hop-shell + Morgan fingerprints to an M12Dataset row.

    The V5 feature cache is built from the same M12 parquet, so row ``i`` of
    the cache corresponds to row ``i`` of the M14 dataset.  No evidence-id
    merge is needed, which keeps the hot training path cheap.
    """

    def __init__(self, base: torch.utils.data.Dataset, feature_dir: str | Path):
        self.base = base
        self.feature_dir = Path(feature_dir)
        self.hop = np.load(self.feature_dir / "hop_local.npy")
        self.morgan_context = np.load(self.feature_dir / "morgan_context.npy")
        self.morgan_a = np.load(self.feature_dir / "morgan_a.npy")
        self.morgan_b = np.load(self.feature_dir / "morgan_b.npy")
        lengths = {
            len(self.hop), len(self.morgan_context), len(self.morgan_a), len(self.morgan_b)
        }
        if lengths != {len(base)}:
            raise ValueError(
                f"hop/morgan cache rows {sorted(lengths)} != dataset rows {len(base)}"
            )
        if self.hop.shape[1] != 32:
            raise ValueError(f"hop_local must be 32-d, got {self.hop.shape[1]}")

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        # The training loop reads ``columns``, sample weights, and audit
        # attributes off the dataset; delegate them to the wrapped base.
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        item["hop_a"] = torch.from_numpy(
            np.asarray(self.hop[index, :16], dtype=np.float32)
        )
        item["hop_b"] = torch.from_numpy(
            np.asarray(self.hop[index, 16:], dtype=np.float32)
        )
        item["morgan_context"] = torch.from_numpy(
            np.asarray(self.morgan_context[index], dtype=np.float32)
        )
        item["morgan_a"] = torch.from_numpy(
            np.asarray(self.morgan_a[index], dtype=np.float32)
        )
        item["morgan_b"] = torch.from_numpy(
            np.asarray(self.morgan_b[index], dtype=np.float32)
        )
        return item


class LigUnityDataset(torch.utils.data.Dataset):
    """Attach LigUnity ESM2+UniMol embeddings to an M12Dataset row.

    Arrays are row-aligned with the split parquet:
      ligunity_prot.npy [n, 128]  protein tower embedding per target sequence
      ligunity_a.npy    [n, 128]  UniMol ligand embedding for molecule_a
      ligunity_b.npy    [n, 128]  UniMol ligand embedding for molecule_b
    """

    def __init__(self, base: torch.utils.data.Dataset, feature_dir: str | Path):
        self.base = base
        self.feature_dir = Path(feature_dir)
        self.prot = np.load(self.feature_dir / "ligunity_prot.npy")
        self.ligand_a = np.load(self.feature_dir / "ligunity_a.npy")
        self.ligand_b = np.load(self.feature_dir / "ligunity_b.npy")
        lengths = {len(self.prot), len(self.ligand_a), len(self.ligand_b)}
        if lengths != {len(base)}:
            raise ValueError(
                f"LigUnity cache rows {sorted(lengths)} != dataset rows {len(base)}"
            )
        if self.prot.shape[1] != 128 or self.ligand_a.shape[1] != 128:
            raise ValueError(
                "LigUnity embeddings must be 128-d, got "
                f"{self.prot.shape[1]}/{self.ligand_a.shape[1]}"
            )

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        item["ligunity_prot"] = torch.from_numpy(
            np.asarray(self.prot[index], dtype=np.float32)
        )
        item["ligunity_a"] = torch.from_numpy(
            np.asarray(self.ligand_a[index], dtype=np.float32)
        )
        item["ligunity_b"] = torch.from_numpy(
            np.asarray(self.ligand_b[index], dtype=np.float32)
        )
        return item



class ContactMDNDataset(torch.utils.data.Dataset):
    """Attach all-atom ligand/pocket tensors for the contact-MDN branch.

    ``cache_dir`` is produced by experiments/contact_mdn/scripts/build_contact_cache.py
    and contains target_<chembl>.pt files.  Missing target/molecule entries are
    padded with masks; the model branch is a no-op for those rows.
    """

    LIGAND_MAX = 80
    POCKET_MAX = 256
    BOND_MAX = 160

    def __init__(self, base: torch.utils.data.Dataset, cache_dir: str | Path):
        self.base = base
        self.cache_dir = Path(cache_dir)
        self._cache: dict[str, dict[str, Any] | None] = {}

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def _payload(self, target: str) -> dict[str, Any] | None:
        if target not in self._cache:
            path = self.cache_dir / f"target_{target}.pt"
            self._cache[target] = (
                torch.load(path, map_location="cpu", weights_only=False)
                if path.exists()
                else None
            )
        return self._cache[target]

    def _side(self, item: dict[str, Any], payload: dict[str, Any] | None, index: int, side: str) -> None:
        columns = self.base.columns
        molecule = str(columns[f"molecule_{side}_id"][index])
        ligand = payload["molecules"].get(molecule) if payload is not None else None
        lig_type = torch.zeros(self.LIGAND_MAX, dtype=torch.long)
        lig_xyz = torch.zeros(self.LIGAND_MAX, 3, dtype=torch.float32)
        lig_mask = torch.zeros(self.LIGAND_MAX, dtype=torch.bool)
        bond_index = torch.zeros(2, self.BOND_MAX, dtype=torch.long)
        bond_type = torch.zeros(self.BOND_MAX, dtype=torch.long)
        bond_mask = torch.zeros(self.BOND_MAX, dtype=torch.bool)
        available = False
        if ligand is not None and payload is not None:
            n = int(ligand["lig_type"].shape[0])
            keep = min(n, self.LIGAND_MAX)
            lig_type[:keep] = ligand["lig_type"][:keep]
            lig_xyz[:keep] = ligand["lig_xyz"][:keep]
            lig_mask[:keep] = True
            edges = min(int(ligand["bond_index"].shape[1]), self.BOND_MAX)
            if edges:
                bond_index[:, :edges] = ligand["bond_index"][:, :edges]
                bond_type[:edges] = ligand["bond_type"][:edges]
                bond_mask[:edges] = True
            available = bool(payload["pocket_type"].numel())
        item[f"contact_lig_type_{side}"] = lig_type
        item[f"contact_lig_xyz_{side}"] = lig_xyz
        item[f"contact_lig_mask_{side}"] = lig_mask
        item[f"contact_bond_index_{side}"] = bond_index
        item[f"contact_bond_type_{side}"] = bond_type
        item[f"contact_bond_mask_{side}"] = bond_mask
        item[f"contact_available_{side}"] = available

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        target = str(item["target"])
        payload = self._payload(target)
        pocket_type = torch.zeros(self.POCKET_MAX, dtype=torch.long)
        pocket_xyz = torch.zeros(self.POCKET_MAX, 3, dtype=torch.float32)
        pocket_mask = torch.zeros(self.POCKET_MAX, dtype=torch.bool)
        if payload is not None:
            n = min(int(payload["pocket_type"].shape[0]), self.POCKET_MAX)
            pocket_type[:n] = payload["pocket_type"][:n]
            pocket_xyz[:n] = payload["pocket_xyz"][:n]
            pocket_mask[:n] = True
        item["contact_pocket_type"] = pocket_type
        item["contact_pocket_xyz"] = pocket_xyz
        item["contact_pocket_mask"] = pocket_mask
        self._side(item, payload, index, "a")
        self._side(item, payload, index, "b")
        return item


class ContextANPDataset(torch.utils.data.Dataset):
    """Attach MetaPLI-style cross-target retrieval contexts to M14 rows."""

    CONTEXT_MAX = 16
    CONTEXT_DIM = 387

    def __init__(self, base: torch.utils.data.Dataset, cache_dir: str | Path):
        self.base = base
        self.cache_dir = Path(cache_dir)
        self._cache: dict[str, dict[str, Any] | None] = {}

    def __len__(self) -> int:
        return len(self.base)

    def __getattr__(self, name: str):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def _payload(self, target: str) -> dict[str, Any] | None:
        if target not in self._cache:
            path = self.cache_dir / f"target_{target}.pt"
            self._cache[target] = (
                torch.load(path, map_location="cpu", weights_only=False)
                if path.exists()
                else None
            )
        return self._cache[target]

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.base[index]
        payload = self._payload(str(item["target"]))
        tokens = torch.zeros(self.CONTEXT_MAX, self.CONTEXT_DIM, dtype=torch.float32)
        mask = torch.zeros(self.CONTEXT_MAX, dtype=torch.bool)
        if payload is not None:
            value = payload["context"].float()
            n = min(int(value.shape[0]), self.CONTEXT_MAX)
            if n:
                tokens[:n] = value[:n]
                mask[:n] = True
        item["context_tokens"] = tokens
        item["context_mask"] = mask
        item["context_available"] = bool(mask.any())
        return item

def compute_m12_metrics(
    truth: list[float],
    prediction: list[float],
    labels: list[int],
    logits: list[list[float]],
    endpoints: list[int],
    class_mask: list[bool],
    groups: list[str] | None = None,
    min_cluster_rows: int = 20,
) -> dict[str, Any]:
    y_reg = np.asarray(truth, dtype=np.float64)
    p_reg = np.asarray(prediction, dtype=np.float64)
    y_cls = np.asarray(labels, dtype=np.int64)
    probability = torch.softmax(torch.tensor(logits, dtype=torch.float32), -1).numpy()
    endpoint = np.asarray(endpoints, dtype=np.int64)
    valid = np.asarray(class_mask, dtype=bool)
    group_array = np.asarray(groups, dtype=object) if groups is not None else None
    if group_array is not None and len(group_array) != len(y_reg):
        raise ValueError(
            f"cluster groups 长度不一致：{len(group_array)} != {len(y_reg)}"
        )

    def cluster_summary(selected: np.ndarray) -> dict[str, Any] | None:
        """cluster-macro 指标：避免 global R² 被单个大 cluster 主导。"""
        if group_array is None:
            return None
        buckets: dict[str, list[tuple[float, float]]] = {}
        for group, truth_value, prediction_value in zip(
            group_array[selected], y_reg[selected], p_reg[selected]
        ):
            buckets.setdefault(str(group), []).append(
                (float(truth_value), float(prediction_value))
            )
        r2_values: list[float] = []
        mae_values: list[float] = []
        skipped = 0
        for pairs in buckets.values():
            if len(pairs) < min_cluster_rows:
                skipped += 1
                continue
            cluster_truth = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
            cluster_prediction = np.asarray(
                [pair[1] for pair in pairs], dtype=np.float64
            )
            denominator = float(np.sum((cluster_truth - cluster_truth.mean()) ** 2))
            if denominator <= 0.0:
                skipped += 1
                continue
            r2_values.append(
                1.0
                - float(np.sum((cluster_truth - cluster_prediction) ** 2)) / denominator
            )
            mae_values.append(
                float(np.mean(np.abs(cluster_truth - cluster_prediction)))
            )
        return {
            "clusters_total": len(buckets),
            "clusters_used": len(r2_values),
            "clusters_skipped": skipped,
            "min_cluster_rows": min_cluster_rows,
            "macro_r2": float(np.mean(r2_values)) if r2_values else float("nan"),
            "median_r2": float(np.median(r2_values)) if r2_values else float("nan"),
            "win_rate": (
                float(np.mean(np.asarray(r2_values) > 0.0))
                if r2_values
                else float("nan")
            ),
            "macro_mae": float(np.mean(mae_values)) if mae_values else float("nan"),
        }

    def one_slice(selected: np.ndarray) -> dict[str, Any]:
        classification_selected = selected & valid
        if not selected.any():
            return {
                "rows": 0,
                "classification_rows": 0,
                "regression": None,
                "classification": None,
                "probability": None,
                "cluster": None,
            }
        result: dict[str, Any] = {
            "rows": int(selected.sum()),
            "classification_rows": int(classification_selected.sum()),
            "regression": regression_metrics(y_reg[selected], p_reg[selected]),
            "cluster": cluster_summary(selected),
        }
        if classification_selected.any():
            predicted_class = probability[classification_selected].argmax(axis=1)
            result["classification"] = ordinal_classification_metrics(
                y_cls[classification_selected],
                predicted_class,
                class_names=ORDINAL_FIVE_CLASS_NAMES,
            )
            result["probability"] = probabilistic_classification_metrics(
                y_cls[classification_selected],
                probability[classification_selected],
                class_names=ORDINAL_FIVE_CLASS_NAMES,
            )
        else:
            result["classification"] = None
            result["probability"] = None
        return result

    result = one_slice(np.ones(len(y_reg), dtype=bool))
    result["endpoints"] = {
        ENDPOINT_NAMES[index]: one_slice(endpoint == index) for index in range(2)
    }
    endpoint_r2 = [
        result["endpoints"][name]["regression"]["r2"]
        for name in ENDPOINT_NAMES
        if result["endpoints"][name]["regression"] is not None
    ]
    endpoint_f1 = [
        result["endpoints"][name]["classification"]["macro_f1"]
        for name in ENDPOINT_NAMES
        if result["endpoints"][name]["classification"] is not None
    ]
    balanced_r2 = float(np.mean(endpoint_r2)) if endpoint_r2 else float("nan")
    balanced_f1 = float(np.mean(endpoint_f1)) if endpoint_f1 else float("nan")
    cluster_selection = None
    if group_array is not None:
        endpoint_clusters = [
            result["endpoints"][name]["cluster"]
            for name in ENDPOINT_NAMES
            if result["endpoints"][name]["cluster"] is not None
        ]

        def endpoint_mean(field: str) -> float:
            values = [
                float(cluster[field])
                for cluster in endpoint_clusters
                if math.isfinite(float(cluster[field]))
            ]
            return float(np.mean(values)) if values else float("nan")

        overall_cluster = result["cluster"]
        cluster_selection = {
            "macro_r2": overall_cluster["macro_r2"],
            "median_r2": overall_cluster["median_r2"],
            "win_rate": overall_cluster["win_rate"],
            "clusters_used": overall_cluster["clusters_used"],
            "clusters_total": overall_cluster["clusters_total"],
            "clusters_skipped": overall_cluster["clusters_skipped"],
            "endpoint_macro_r2": endpoint_mean("macro_r2"),
            "endpoint_median_r2": endpoint_mean("median_r2"),
            "endpoint_win_rate": endpoint_mean("win_rate"),
        }
    result["selection"] = {
        "regression_balanced_r2": balanced_r2,
        "classification_balanced_macro_f1": balanced_f1,
        "joint_balanced_score": float(0.5 * balanced_r2 + 0.5 * balanced_f1),
        "cluster": cluster_selection,
    }
    return result


def _assert_frozen(
    path: Path,
    *,
    allow_smoke_subset: bool,
    registered_hashes: dict[Path, str] | None = None,
) -> str:
    observed = sha256_file(path)
    expected = (
        registered_hashes.get(path.resolve())
        if registered_hashes is not None
        else FROZEN_DATA_HASHES.get(path.name)
    )
    if expected is None and not allow_smoke_subset:
        raise RuntimeError(f"正式 M8 只允许登记过的冻结数据文件：{path.name}")
    if expected is not None and observed != expected:
        raise RuntimeError(f"冻结数据哈希不一致：{path.name} {observed} != {expected}")
    return observed


def write_resampled_epoch_sampler(
    path: Path,
    dataset: M8Dataset,
    order: list[int],
    epoch: int,
    seed: int,
    world_size: int,
) -> dict[str, Any]:
    """记录有放回采样的 occurrence，避免把重复 evidence 误报成 DDP 泄漏。"""
    ids = [str(dataset.columns["evidence_id"][index]) for index in order]
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    ranks = np.arange(len(ids), dtype=np.int64) % world_size
    rank_sets = [set(value for value, rank in zip(ids, ranks) if rank == item) for item in range(world_size)]
    overlap = 0
    for left in range(world_size):
        for right in range(left + 1, world_size):
            overlap += len(rank_sets[left] & rank_sets[right])
    table = pa.table(
        {
            "global_occurrence": pa.array(range(len(ids)), pa.int64()),
            "evidence_id": ids,
            "rank": pa.array(ranks, pa.int8()),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return {
        "epoch": epoch,
        "seed": seed,
        "occurrence_count": len(ids),
        "unique_evidence_count": len(set(ids)),
        "duplicate_occurrences": len(ids) - len(set(ids)),
        "ordered_id_sha256": digest,
        "path": str(path),
        "sha256": sha256_file(path),
        "world_size": world_size,
        "cross_rank_repeated_evidence_count": overlap,
        "note": "有放回采样允许同一 evidence 在一个 epoch 出现多次；按 occurrence 分配后 optimizer step 平衡。",
    }


@torch.inference_mode()
def evaluate(
    model,
    dataset: M8Dataset,
    indices: list[int],
    args,
    device: torch.device,
    rank: int,
    world_size: int,
) -> tuple[dict[str, Any] | None, float]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        sampler=indices[rank::world_size],
        num_workers=args.workers,
        collate_fn=collate_m8,
        persistent_workers=args.workers > 0,
        pin_memory=True,
    )
    payload = {
        "index": [], "truth": [], "prediction": [], "label": [], "logits": [],
        "class_mask": [], "endpoint": [], "log_variance": [],
    }
    maximum_antisymmetry = 0.0
    for batch_index, batch in enumerate(loader):
        batch = device_batch(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(model_batch_m8(batch))
            if batch_index == 0:
                reverse = model(swap_model_batch_m8(model_batch_m8(batch)))
                maximum_antisymmetry = max(
                    maximum_antisymmetry,
                    float((output.regression + reverse.regression).abs().max()),
                )
        payload["index"].extend(batch["indices"])
        payload["truth"].extend(batch["delta"].cpu().tolist())
        payload["prediction"].extend(output.regression.float().cpu().tolist())
        payload["label"].extend(batch["class_label"].cpu().tolist())
        payload["logits"].extend(output.logits.float().cpu().tolist())
        payload["class_mask"].extend(batch["class_mask"].cpu().tolist())
        payload["endpoint"].extend(batch["endpoint"].cpu().tolist())
        if output.log_variance is not None:
            payload["log_variance"].extend(output.log_variance.float().cpu().tolist())
        else:
            payload["log_variance"].extend([float("nan")] * len(batch["indices"]))
    if world_size == 1:
        # Avoid pickling and immediately unpickling the full validation payload
        # in the common single-GPU M13 path.
        gathered = [payload]
    else:
        gathered = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(payload, gathered, dst=0)
    anti = torch.tensor(maximum_antisymmetry, device=device)
    dist.all_reduce(anti, op=dist.ReduceOp.MAX)
    if rank != 0:
        return None, float(anti.item())
    merged = {key: sum((part[key] for part in gathered), []) for key in payload}
    order = np.argsort(merged["index"])
    for key in merged:
        merged[key] = [merged[key][index] for index in order]
    if len(merged["index"]) != len(indices) or len(set(merged["index"])) != len(indices):
        raise RuntimeError("分布式评价 ID 并集/唯一性审计失败")
    if args.model_version in {"m12", "m13"}:
        cluster_column = getattr(dataset, "columns", {}).get("sequence_cluster")
        cluster_groups = (
            [str(cluster_column[int(index)]) for index in merged["index"]]
            if cluster_column is not None
            else None
        )
        result = compute_m12_metrics(
            merged["truth"],
            merged["prediction"],
            merged["label"],
            merged["logits"],
            merged["endpoint"],
            merged["class_mask"],
            groups=cluster_groups,
            min_cluster_rows=args.min_cluster_rows,
        )
        result["classification_nonconflict"] = result["classification"]
        if args.model_version == "m13":
            if len(merged["log_variance"]) != len(merged["truth"]):
                raise RuntimeError("M13 评价缺少逐样本 log_variance")
            result["probabilistic_regression"] = gaussian_predictive_metrics(
                merged["truth"], merged["prediction"], merged["log_variance"]
            )
            endpoint_array = np.asarray(merged["endpoint"], dtype=np.int64)
            for endpoint_index, endpoint_name in enumerate(ENDPOINT_NAMES):
                selected = np.flatnonzero(endpoint_array == endpoint_index)
                result["endpoints"][endpoint_name]["probabilistic_regression"] = (
                    gaussian_predictive_metrics(
                        [merged["truth"][index] for index in selected],
                        [merged["prediction"][index] for index in selected],
                        [merged["log_variance"][index] for index in selected],
                    )
                )
            result["selection"]["probabilistic_balanced_nll"] = float(
                (1.0 - args.regression_kd_weight)
                * result["endpoints"]["Ki"]["probabilistic_regression"]["gaussian_nll"]
                + args.regression_kd_weight
                * result["endpoints"]["Kd"]["probabilistic_regression"]["gaussian_nll"]
            )
    else:
        result = compute_metrics(
            merged["truth"], merged["prediction"], merged["label"], merged["logits"]
        )
    valid = [index for index, flag in enumerate(merged["class_mask"]) if flag]
    if args.model_version not in {"m12", "m13"}:
        result["classification_nonconflict"] = compute_metrics(
            [merged["truth"][index] for index in valid],
            [merged["prediction"][index] for index in valid],
            [merged["label"][index] for index in valid],
            [merged["logits"][index] for index in valid],
        )["classification"]
    result["rows"] = len(indices)
    result["class_nonconflict_rows"] = len(valid)
    result["max_bf16_antisymmetry_error"] = float(anti.item())
    return result, float(anti.item())


def _shuffle_protein_targets_(
    batch: dict[str, Any],
    probability: float,
    device: torch.device,
    generator: torch.Generator,
) -> None:
    """按样本概率打乱 batch 内的蛋白上下文。

    只打乱被选中的样本，并在这些样本内部做置换；这样 ``probability`` 就是
    被切断“正确蛋白—标签对应”的样本比例。protein/pocket 的所有字段使用同一
    置换，保持同一靶点的 pooled/pocket 输入仍然对应。

    使用独立的 ``generator``，避免 shuffle 消耗全局 RNG 从而改变 dropout /
    kernel 的随机流；否则 shuffle 臂与对照臂的噪声实现会不同。
    """
    tokens = batch.get("protein_tokens")
    if tokens is None or tokens.shape[0] < 2:
        return
    selected = torch.rand(
        tokens.shape[0], device=device, generator=generator
    ) < probability
    indices = torch.nonzero(selected, as_tuple=False).flatten()
    if indices.numel() < 2:
        return
    permutation = indices[
        torch.randperm(indices.numel(), device=device, generator=generator)
    ]
    for key in (
        "protein_tokens",
        "protein_mask",
        "protein_expected_3di_tokens",
        "protein_expected_3di_mask",
        "protein_keyness",
        "keyness_labels",
        "keyness_mask",
        "pocket_tokens",
        "pocket_mask",
        "pocket_contact",
    ):
        if key in batch:
            replacement = batch[key][permutation]
            batch[key] = batch[key].clone()
            batch[key][indices] = replacement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/application/m7/support_sets/S300k.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"))
    parser.add_argument("--graph-cache", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.lmdb"))
    parser.add_argument("--esm-cache", type=Path, default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"))
    parser.add_argument("--topology-cache", type=Path, default=Path("data/processed/application/m8/features/topology_fragment.lmdb"))
    parser.add_argument("--topology-manifest", type=Path, default=Path("data/processed/application/m8/features/topology_fragment.manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument(
        "--selection-metric",
        choices=[
            "auto",
            "probabilistic_nll",
            "cluster_macro_r2",
            "cluster_median_r2",
            "hybrid",
        ],
        default="auto",
        help=(
            "checkpoint 选择指标。auto 保持历史行为（M13=NLL，其他=R²）；"
            "cluster_* 用 cluster-macro 指标并另存 best_cold.pt，不覆盖 best.pt。"
        ),
    )
    parser.add_argument(
        "--cold-checkpoint-name",
        default="best_cold.pt",
        help="按 --selection-metric 选出的冷感知 checkpoint 文件名",
    )
    parser.add_argument(
        "--min-cluster-rows",
        type=int,
        default=20,
        help="cluster-macro 指标只统计行数不少于该值的 cluster",
    )
    parser.add_argument(
        "--require-nonnegative-global-r2",
        action="store_true",
        help="冷感知选模时要求 global balanced R² 不为负，避免只讨好大 cluster",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--pretrained-lr-scale",
        type=float,
        default=1.0,
        help="M7 迁移参数相对新参数的学习率倍率；1 表示统一学习率",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "muon", "block_adam_spectral", "block_adam_rms"],
        default="adamw",
        help=(
            "adamw: baseline; muon: orthogonalized momentum on 2-D weights; "
            "block_adam_spectral/rms: Adam updates with each row-block "
            "rescaled to unit spectral norm / unit RMS."
        ),
    )
    parser.add_argument(
        "--optimizer-lr-scale",
        type=float,
        default=None,
        help="Per-mode default scale (muon 30, spectral 8, otherwise 1).",
    )
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--block-rows", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--model-version", choices=["m8", "m9", "m12", "m13"], default="m8")
    parser.add_argument(
        "--protein-mode",
        choices=[
            "pooled",
            "residue",
            "pocket",
            "pocket_contact",
            "3di_bridge",
            "psichic_regions",
        ],
        default="pooled",
    )
    parser.add_argument("--psichic-region-cache", type=Path)
    parser.add_argument("--psichic-pair-cache", type=Path)
    parser.add_argument("--psichic-side-adapter", action="store_true")
    parser.add_argument("--psichic-pair-dim", type=int, default=200)
    parser.add_argument(
        "--protein-target-shuffle-prob",
        type=float,
        default=0.0,
        help=(
            "训练时按样本概率打乱 batch 内的蛋白输入（protein/pocket 同步），"
            "用于模拟 target-cold、抑制靶点特异性记忆；验证/测试永不打乱。"
        ),
    )
    parser.add_argument(
        "--protein-gate-mode",
        choices=["none", "scalar"],
        default="none",
        help="蛋白通路门控；scalar 用可学习标量 gate 收缩 protein latents",
    )
    parser.add_argument(
        "--protein-gate-init",
        type=float,
        default=0.05,
        help="scalar gate 的 sigmoid 初值，训练初始等价于弱蛋白通路",
    )
    parser.add_argument(
        "--protein-null-prob",
        type=float,
        default=0.0,
        help="训练时按样本概率把蛋白 latents 替换为可学习 null token",
    )
    parser.add_argument(
        "--use-pocket-phys",
        action="store_true",
        help="额外加入 12 维 P2Rank/PDBe 口袋物理统计分支（M13/M14-B5）",
    )
    parser.add_argument("--pocket-phys-train", type=Path)
    parser.add_argument("--pocket-phys-validation", type=Path)
    parser.add_argument(
        "--pocket-phys-scale",
        type=float,
        default=1.0,
        help="口袋物理分支的可学习标量初值；>1 可增强其初始权重",
    )
    parser.add_argument("--pocket-phys-bottleneck", type=int, default=8)
    parser.add_argument("--pocket-phys-dropout", type=float, default=0.5)
    parser.add_argument(
        "--protein-residue-cache",
        type=Path,
        default=Path("data/processed/application/m7/features/esm2_residue_tokens.lmdb"),
    )
    parser.add_argument("--protein-pocket-map", type=Path)
    parser.add_argument("--protein-pocket-contact-map", type=Path)
    parser.add_argument("--protein-expected-3di-cache", type=Path)
    parser.add_argument("--protein-keyness-label-cache", type=Path)
    parser.add_argument("--protein-keyness-score-cache", type=Path)
    parser.add_argument(
        "--protein-max-residues",
        type=int,
        default=128,
        help="3di_bridge 每序列压缩后的最大 token 数（默认 128；建议 512 保留局部 3Di）",
    )
    parser.add_argument(
        "--three-di-key-mode",
        choices=["predicted", "confidence", "none"],
        default="predicted",
    )
    parser.add_argument("--keyness-aux-weight", type=float, default=0.05)
    parser.add_argument(
        "--three-di-control",
        choices=["none", "esm_only", "shuffled", "random"],
        default="none",
        help="esm_only 冻结 3Di 分支；shuffled/random 由启动脚本选择对应 cache",
    )
    parser.add_argument("--three-di-hidden-dim", type=int, default=128)
    parser.add_argument("--three-di-regions", type=int, default=8)
    parser.add_argument("--shell-hops", type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument("--evidence-weighting", action="store_true")
    parser.add_argument(
        "--sequence-cluster-weighting",
        action="store_true",
        help="multiply train evidence weights by capped inverse-sqrt sequence-cluster weights",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=["uniform", "balanced-tail"],
        default="uniform",
        help="仅训练 sampler；validation 永远逐行等权且不重采样",
    )
    parser.add_argument("--sampling-weights", type=Path)
    parser.add_argument(
        "--class-weighting", choices=["inverse", "none"], default="inverse"
    )
    parser.add_argument(
        "--derived-train-manifest",
        type=Path,
        help="clean train 与 warm-start 父训练集不同时的来源链审计",
    )
    parser.add_argument(
        "--data-manifest",
        type=Path,
        help="新协议 train/validation/test 的正式路径与 SHA 登记清单",
    )
    parser.add_argument("--interaction-layers", type=int, choices=[2, 3], default=3)
    parser.add_argument("--fragment-cross-layers", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--interaction-module",
        choices=["attention", "ot_replace", "ot_hybrid"],
        default="attention",
        help="分子↔蛋白交互块：原 softmax 注意力、OT 替换或零初始化 OT 并联分支",
    )
    parser.add_argument("--ot-epsilon", type=float, default=0.1)
    parser.add_argument("--ot-iterations", type=int, default=20)
    parser.add_argument("--ot-unbalanced", action="store_true")
    parser.add_argument("--ot-rho", type=float, default=1.0)
    parser.add_argument("--ot-temperature", type=float, default=1.0)
    parser.add_argument("--ot-hybrid-init", type=float, default=0.0)
    parser.add_argument(
        "--ot-checkpoint",
        action="store_true",
        help="对 Sinkhorn 迭代做 activation checkpoint（省显存、略慢）",
    )
    parser.add_argument(
        "--use-hop-morgan",
        action="store_true",
        help="在 readout 上并联 V5 的 hop-shell + Morgan 零初始化侧分支",
    )
    parser.add_argument("--hop-morgan-train-dir", type=Path)
    parser.add_argument("--hop-morgan-validation-dir", type=Path)
    parser.add_argument("--hop-morgan-hidden", type=int, default=64)
    parser.add_argument(
        "--use-ligunity",
        action="store_true",
        help="在 readout 上并联 LigUnity ESM2+UniMol 零初始化侧分支",
    )
    parser.add_argument("--ligunity-train-dir", type=Path)
    parser.add_argument("--ligunity-validation-dir", type=Path)
    parser.add_argument("--ligunity-hidden", type=int, default=64)
    parser.add_argument("--ligunity-input-dim", type=int, default=128)
    parser.add_argument(
        "--use-contact-mdn",
        action="store_true",
        help="add the all-atom contact-MDN side branch (requires --contact-cache)",
    )
    parser.add_argument("--contact-cache", type=Path)
    parser.add_argument("--contact-aux-weight", type=float, default=0.05)
    parser.add_argument("--contact-mdn-hidden", type=int, default=128)
    parser.add_argument("--contact-topk", type=int, default=8)
    parser.add_argument(
        "--use-context-anp",
        action="store_true",
        help="add MetaPLI-style cross-target retrieval + ANP-lite context branch",
    )
    parser.add_argument("--context-cache", type=Path)
    parser.add_argument("--context-anp-hidden", type=int, default=128)
    parser.add_argument("--context-topk", type=int, default=16)
    parser.add_argument("--protein-latents", type=int, default=16)
    parser.add_argument("--lambda-cls", type=float, default=0.2)
    parser.add_argument(
        "--regression-kd-weight",
        type=float,
        default=0.35,
        help="M12 回归端点混合中 Kd 的权重；Ki 权重为 1-该值",
    )
    parser.add_argument(
        "--classification-kd-weight",
        type=float,
        default=0.5,
        help="M12 五级分类端点混合中 Kd 的权重",
    )
    parser.add_argument("--predict-log-variance", action="store_true")
    parser.add_argument("--sigma-floor", type=float, default=0.05)
    parser.add_argument("--initial-sigma", type=float, default=0.40)
    parser.add_argument(
        "--scale-mode",
        choices=["heteroscedastic", "endpoint_constant"],
        default="heteroscedastic",
        help="M13 predictive-scale parameterization",
    )
    parser.add_argument(
        "--scale-lr-scale",
        type=float,
        default=1.0,
        help="M13 scale-parameter learning rate relative to --lr",
    )
    parser.add_argument(
        "--scale-warmup-epochs",
        type=int,
        default=0,
        help="M13 epochs that train the mean while suppressing scale gradients",
    )
    parser.add_argument(
        "--detach-scale-features",
        action="store_true",
        help="M13 scale head reads detached trunk features and cannot update the mean trunk",
    )
    parser.add_argument(
        "--kd-residual-adapter-dim",
        type=int,
        choices=[0, 32, 64, 128],
        default=0,
        help="M13 zero-initialized Kd-only nonlinear residual adapter width",
    )
    parser.add_argument(
        "--decoupled-mean-scale-loss",
        action="store_true",
        help="M13 B5: independent mean loss plus detached-residual scale likelihood",
    )
    parser.add_argument(
        "--mean-mse-weight",
        type=float,
        default=0.0,
        help="B5 mean loss mixture: (1-w) Huber + w * half squared error",
    )
    parser.add_argument(
        "--kd-huber-delta",
        type=float,
        default=0.5,
        help="B5 Kd-only Huber delta; Ki remains fixed at 0.5",
    )
    parser.add_argument(
        "--kd-mean-mse-weight",
        type=float,
        default=0.0,
        help="B5 Kd-only half-squared-error mixture weight",
    )
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="从同一输出目录的 last.pt 恢复模型、优化器、全局 epoch、学习率和早停状态",
    )
    parser.add_argument("--smoke-rows", type=int, default=0)
    args = parser.parse_args()

    if args.init_checkpoint is not None and args.resume_checkpoint is not None:
        raise ValueError("init_checkpoint 与 resume_checkpoint 不能同时使用")
    if not torch.cuda.is_available():
        raise RuntimeError("M8 训练必须使用 CUDA")
    if args.smoke_rows < 0:
        raise ValueError("smoke_rows 不能为负")
    if not 0.0 <= args.protein_target_shuffle_prob <= 1.0:
        raise ValueError("protein-target-shuffle-prob 必须位于 [0,1]")
    if not 0.0 <= args.protein_null_prob <= 1.0:
        raise ValueError("protein-null-prob 必须位于 [0,1]")
    if args.protein_gate_mode != "none" and args.model_version not in {"m9", "m12", "m13"}:
        raise ValueError("protein-gate 只支持 m9/m12/m13 模型")
    if not 0 < args.pretrained_lr_scale <= 1:
        raise ValueError("pretrained_lr_scale 必须在 (0,1] 内")
    if (
        args.pretrained_lr_scale != 1.0
        and args.init_checkpoint is None
        and args.resume_checkpoint is None
    ):
        raise ValueError("差分学习率要求 init_checkpoint 或 resume_checkpoint，以识别参数组")
    if args.sampling_mode == "balanced-tail" and args.sampling_weights is None:
        raise ValueError("balanced-tail 必须提供 sampling_weights")
    if args.sequence_cluster_weighting and not args.evidence_weighting:
        raise ValueError("sequence-cluster-weighting requires --evidence-weighting")
    if not 0 < args.regression_kd_weight < 1:
        raise ValueError("regression-kd-weight 必须位于 (0,1)")
    if not 0 < args.classification_kd_weight < 1:
        raise ValueError("classification-kd-weight 必须位于 (0,1)")
    if args.predict_log_variance and args.model_version != "m13":
        raise NotImplementedError("M12 首轮冻结方案不启用不确定性损失；请在 B5 消融实现")
    if args.model_version == "m13" and not 0 < args.sigma_floor < args.initial_sigma:
        raise ValueError("M13 必须满足 0 < sigma-floor < initial-sigma")
    if args.model_version == "m13" and args.lambda_cls != 0.0:
        raise ValueError("M13 五级概率由同一分布导出，要求 --lambda-cls 0")
    if not 0 < args.scale_lr_scale <= 1.0:
        raise ValueError("scale-lr-scale 必须位于 (0,1]")
    if args.scale_warmup_epochs < 0 or args.scale_warmup_epochs >= args.epochs:
        raise ValueError("scale-warmup-epochs 必须位于 [0, epochs)")
    if not 0.0 <= args.mean_mse_weight <= 1.0:
        raise ValueError("mean-mse-weight 必须位于 [0,1]")
    if args.kd_huber_delta <= 0.0:
        raise ValueError("kd-huber-delta 必须为正数")
    if not 0.0 <= args.kd_mean_mse_weight <= 1.0:
        raise ValueError("kd-mean-mse-weight 必须位于 [0,1]")
    if args.decoupled_mean_scale_loss and (
        args.model_version != "m13"
        or args.scale_mode != "heteroscedastic"
        or not args.detach_scale_features
    ):
        raise ValueError(
            "B5 decoupled loss 要求 M13 heteroscedastic scale 和 --detach-scale-features"
        )
    if not args.decoupled_mean_scale_loss and args.mean_mse_weight != 0.0:
        raise ValueError("mean-mse-weight 只适用于 --decoupled-mean-scale-loss")
    if not args.decoupled_mean_scale_loss and (
        args.kd_huber_delta != 0.5 or args.kd_mean_mse_weight != 0.0
    ):
        raise ValueError("Kd mean loss消融只适用于 --decoupled-mean-scale-loss")
    if args.model_version != "m13" and (
        args.scale_mode != "heteroscedastic"
        or args.scale_lr_scale != 1.0
        or args.scale_warmup_epochs != 0
        or args.detach_scale_features
        or args.kd_residual_adapter_dim != 0
        or args.decoupled_mean_scale_loss
        or args.mean_mse_weight != 0.0
        or args.kd_huber_delta != 0.5
        or args.kd_mean_mse_weight != 0.0
    ):
        raise ValueError("scale-mode/LR/warmup 消融只适用于 M13")
    data_manifest: dict[str, Any] | None = None
    registered_hashes: dict[Path, str] | None = None
    if args.data_manifest is not None:
        data_manifest = json.loads(args.data_manifest.resolve().read_text(encoding="utf-8"))
        registered_hashes = {
            Path(value["path"]).resolve(): str(value["sha256"])
            for value in data_manifest.get("artifacts", {}).values()
        }
        if not registered_hashes:
            raise ValueError("data manifest 未登记任何 artifacts")
    if args.model_version in {"m12", "m13"}:
        if args.data_manifest is None:
            raise ValueError("M12/M13 必须提供冻结 data manifest")
        assert_m12_development_paths(
            train=args.train,
            validation=args.validation,
            manifest_path=args.data_manifest,
        )
    train_hash = _assert_frozen(
        args.train.resolve(),
        allow_smoke_subset=args.smoke_rows > 0,
        registered_hashes=registered_hashes,
    )
    validation_hash = _assert_frozen(
        args.validation.resolve(),
        allow_smoke_subset=False,
        registered_hashes=registered_hashes,
    )
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_options = {
        "protein_mode": args.protein_mode,
        "protein_residue_cache_path": args.protein_residue_cache.resolve()
        if args.protein_mode in {"residue", "pocket", "pocket_contact", "3di_bridge"}
        else None,
        "protein_pocket_map_path": args.protein_pocket_map.resolve()
        if args.protein_mode == "pocket" and args.protein_pocket_map is not None
        else None,
        "protein_pocket_contact_map_path": args.protein_pocket_contact_map.resolve()
        if args.protein_mode == "pocket_contact"
        and args.protein_pocket_contact_map is not None
        else None,
        "protein_expected_3di_cache_path": args.protein_expected_3di_cache.resolve()
        if args.protein_mode == "3di_bridge"
        and args.protein_expected_3di_cache is not None
        else None,
        "protein_keyness_label_cache_path": args.protein_keyness_label_cache.resolve()
        if args.protein_mode == "3di_bridge"
        and args.protein_keyness_label_cache is not None
        else None,
        "protein_keyness_score_cache_path": args.protein_keyness_score_cache.resolve()
        if args.protein_mode == "3di_bridge"
        and args.protein_keyness_score_cache is not None
        else None,
        "protein_max_residues": int(args.protein_max_residues),
        "psichic_region_cache_path": args.psichic_region_cache.resolve()
        if args.psichic_region_cache is not None
        else None,
        "psichic_pair_cache_path": args.psichic_pair_cache.resolve()
        if args.psichic_pair_cache is not None
        else None,
    }
    if args.protein_mode == "pocket" and args.protein_pocket_map is None:
        raise ValueError("protein-mode=pocket requires --protein-pocket-map")
    if args.protein_mode == "pocket_contact" and args.protein_pocket_contact_map is None:
        raise ValueError(
            "protein-mode=pocket_contact requires --protein-pocket-contact-map"
        )
    if args.protein_mode == "3di_bridge":
        if args.model_version != "m13":
            raise ValueError("protein-mode=3di_bridge 只支持 --model-version m13")
        if args.protein_expected_3di_cache is None:
            raise ValueError(
                "protein-mode=3di_bridge requires --protein-expected-3di-cache"
            )
        if not args.protein_residue_cache.exists():
            raise FileNotFoundError(args.protein_residue_cache)
        if not args.protein_expected_3di_cache.exists():
            raise FileNotFoundError(args.protein_expected_3di_cache)
        if args.protein_pocket_contact_map is not None:
            raise ValueError("3di_bridge 与 pocket_contact 不能同时启用")
    if args.protein_mode == "psichic_regions":
        if args.model_version != "m13":
            raise ValueError("protein-mode=psichic_regions 目前只支持 --model-version m13")
        if args.psichic_region_cache is None:
            raise ValueError(
                "protein-mode=psichic_regions requires --psichic-region-cache"
            )
        if not args.psichic_region_cache.exists():
            raise FileNotFoundError(args.psichic_region_cache)
        if args.psichic_side_adapter:
            if args.psichic_pair_cache is None:
                raise ValueError(
                    "--psichic-side-adapter requires --psichic-pair-cache"
                )
            if not args.psichic_pair_cache.exists():
                raise FileNotFoundError(args.psichic_pair_cache)
    if args.use_pocket_phys:
        if args.model_version != "m13":
            raise ValueError("--use-pocket-phys 目前只支持 --model-version m13")
        if args.pocket_phys_train is None or args.pocket_phys_validation is None:
            raise ValueError(
                "--use-pocket-phys 需要 --pocket-phys-train 和 "
                "--pocket-phys-validation"
            )
    if args.use_contact_mdn:
        if args.model_version not in {"m9", "m12", "m13"}:
            raise ValueError("contact-MDN 只支持 m9/m12/m13")
        if args.contact_cache is None:
            raise ValueError("--use-contact-mdn 需要 --contact-cache")
        if not args.contact_cache.exists():
            raise FileNotFoundError(args.contact_cache)
    if args.use_context_anp:
        if args.model_version not in {"m9", "m12", "m13"}:
            raise ValueError("context-ANP 只支持 m9/m12/m13")
        if args.context_cache is None:
            raise ValueError("--use-context-anp 需要 --context-cache")
        if not args.context_cache.exists():
            raise FileNotFoundError(args.context_cache)
    dataset_class = M12Dataset if args.model_version in {"m12", "m13"} else M8Dataset
    train_dataset = dataset_class(
        args.train.resolve(),
        args.esm_cache.resolve(),
        args.graph_cache.resolve(),
        args.topology_cache.resolve(),
        sequence_cluster_weighting=args.sequence_cluster_weighting,
        pocket_phys_path=args.pocket_phys_train.resolve()
        if args.pocket_phys_train is not None
        else None,
        **dataset_options,
    )
    validation_dataset = dataset_class(
        args.validation.resolve(),
        args.esm_cache.resolve(),
        args.graph_cache.resolve(),
        args.topology_cache.resolve(),
        pocket_phys_path=args.pocket_phys_validation.resolve()
        if args.pocket_phys_validation is not None
        else None,
        **dataset_options,
    )
    if args.use_hop_morgan:
        if args.hop_morgan_train_dir is None or args.hop_morgan_validation_dir is None:
            raise ValueError(
                "--use-hop-morgan 需要 --hop-morgan-train-dir 和 "
                "--hop-morgan-validation-dir"
            )
        train_dataset = HopMorganDataset(
            train_dataset, args.hop_morgan_train_dir.resolve()
        )
        validation_dataset = HopMorganDataset(
            validation_dataset, args.hop_morgan_validation_dir.resolve()
        )
    if args.use_ligunity:
        if args.ligunity_train_dir is None or args.ligunity_validation_dir is None:
            raise ValueError(
                "--use-ligunity 需要 --ligunity-train-dir 和 "
                "--ligunity-validation-dir"
            )
        if args.model_version not in {"m9", "m12", "m13"}:
            raise ValueError("LigUnity side branch 只支持 m9/m12/m13")
        train_dataset = LigUnityDataset(
            train_dataset, args.ligunity_train_dir.resolve()
        )
        validation_dataset = LigUnityDataset(
            validation_dataset, args.ligunity_validation_dir.resolve()
        )
    if args.use_contact_mdn:
        train_dataset = ContactMDNDataset(train_dataset, args.contact_cache.resolve())
        validation_dataset = ContactMDNDataset(
            validation_dataset, args.contact_cache.resolve()
        )
    if args.use_context_anp:
        train_dataset = ContextANPDataset(train_dataset, args.context_cache.resolve())
        validation_dataset = ContextANPDataset(
            validation_dataset, args.context_cache.resolve()
        )
    train_indices = list(range(len(train_dataset)))
    validation_indices = list(range(len(validation_dataset)))
    if args.smoke_rows:
        train_indices = train_indices[: args.smoke_rows]
        validation_indices = validation_indices[: min(args.smoke_rows, len(validation_indices))]

    if args.protein_mode == "3di_bridge":
        from bioisostere_pipeline.modeling.three_di_bridge.model import (
            M13ThreeDiBridgeDelta,
        )

        model_class = M13ThreeDiBridgeDelta
    else:
        model_class = {
            "m8": M8BidirectionalMoleculeFragmentDelta,
            "m9": M9MultiScaleBidirectionalDelta,
            "m12": M12EndpointAwareMultiTaskDelta,
            "m13": M13ProbabilisticEndpointDelta,
        }[args.model_version]
    model_options = {
        "dimension": 384,
        "heads": 8,
        "interaction_layers": args.interaction_layers,
        "protein_latent_count": args.protein_latents,
        "protein_layers": 2,
        "fragment_cross_layers": args.fragment_cross_layers,
        "endpoint_dim": 16,
        "dropout": args.dropout,
    }
    if args.protein_mode == "psichic_regions":
        model_options["protein_input_dim"] = 200
        model_options["use_psichic_side_adapter"] = bool(args.psichic_side_adapter)
        model_options["psichic_pair_dim"] = int(args.psichic_pair_dim)
    if args.model_version not in {"m12", "m13"}:
        model_options["class_count"] = 4
    elif args.model_version == "m12":
        model_options["predict_log_variance"] = args.predict_log_variance
    else:
        model_options["sigma_floor"] = args.sigma_floor
        model_options["initial_sigma"] = args.initial_sigma
        model_options["scale_mode"] = args.scale_mode
        model_options["detach_scale_features"] = args.detach_scale_features
        model_options["kd_residual_adapter_dim"] = args.kd_residual_adapter_dim
    if args.model_version in {"m9", "m12", "m13"}:
        model_options["shell_hops"] = args.shell_hops
        model_options["protein_gate_mode"] = args.protein_gate_mode
        model_options["protein_gate_init"] = args.protein_gate_init
        model_options["protein_null_prob"] = args.protein_null_prob
        if args.protein_mode == "3di_bridge" and args.interaction_module != "attention":
            raise ValueError("3di_bridge 分支暂不支持 OT interaction")
        if args.protein_mode != "3di_bridge":
            model_options["interaction_module"] = args.interaction_module
            model_options["ot_epsilon"] = args.ot_epsilon
            model_options["ot_iterations"] = args.ot_iterations
            model_options["ot_unbalanced"] = args.ot_unbalanced
            model_options["ot_rho"] = args.ot_rho
            model_options["ot_temperature"] = args.ot_temperature
            model_options["ot_hybrid_init"] = args.ot_hybrid_init
            model_options["ot_checkpoint"] = args.ot_checkpoint
            model_options["use_hop_morgan"] = bool(args.use_hop_morgan)
            model_options["hop_morgan_hidden"] = int(args.hop_morgan_hidden)
            model_options["use_ligunity"] = bool(args.use_ligunity)
            model_options["ligunity_hidden"] = int(args.ligunity_hidden)
            model_options["ligunity_input_dim"] = int(args.ligunity_input_dim)
            model_options["use_contact_mdn"] = bool(args.use_contact_mdn)
            model_options["contact_mdn_hidden"] = int(args.contact_mdn_hidden)
            model_options["contact_topk"] = int(args.contact_topk)
            model_options["use_context_anp"] = bool(args.use_context_anp)
            model_options["context_anp_hidden"] = int(args.context_anp_hidden)
            model_options["context_topk"] = int(args.context_topk)
    elif args.interaction_module != "attention":
        raise ValueError("OT interaction 目前只支持 m9/m12/m13 模型")
    if args.use_pocket_phys:
        model_options["use_pocket_phys"] = True
        model_options["pocket_phys_dim"] = 12
        model_options["pocket_phys_bottleneck"] = int(args.pocket_phys_bottleneck)
        model_options["pocket_phys_dropout"] = float(args.pocket_phys_dropout)
        model_options["pocket_phys_scale_init"] = float(args.pocket_phys_scale)
    if args.protein_mode == "pocket_contact":
        if args.model_version not in {"m9", "m12", "m13"}:
            raise ValueError("pocket_contact 只支持 m9/m12/m13 模型")
        model_options["use_pocket_contact"] = True
        model_options["pocket_input_dim"] = 480
        model_options["pocket_layers"] = 2
        model_options["pocket_graph_layers"] = 2
        model_options["pocket_contact_bins"] = 6
    if args.protein_mode == "3di_bridge":
        model_options["three_di_key_mode"] = args.three_di_key_mode
        model_options["keyness_aux_weight"] = args.keyness_aux_weight
        model_options["three_di_control"] = (
            "esm_only" if args.three_di_control == "esm_only" else "none"
        )
        model_options["three_di_hidden_dim"] = args.three_di_hidden_dim
        model_options["three_di_regions"] = args.three_di_regions
    args.use_pocket_contact = bool(model_options.get("use_pocket_contact", False))
    args.pocket_layers = int(model_options.get("pocket_layers", 2))
    args.pocket_graph_layers = int(model_options.get("pocket_graph_layers", 2))
    args.pocket_contact_bins = int(model_options.get("pocket_contact_bins", 6))
    model = model_class(**model_options).to(device)
    initialization: dict[str, Any] = {"mode": "random"}
    copied_parameter_names: set[str] = set()
    resume_checkpoint: dict[str, Any] | None = None
    resume_start_epoch = 0
    resume_progress: dict[str, Any] | None = None
    if args.resume_checkpoint:
        resume_path = args.resume_checkpoint.resolve()
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if args.model_version == "m12":
            assert_m12_checkpoint_allowed(resume_checkpoint, mode="resume")
        required_keys = {"model", "optimizer", "epoch", "config", "metrics"}
        missing_keys = sorted(required_keys - set(resume_checkpoint))
        if missing_keys:
            raise ValueError(f"resume checkpoint 缺少字段：{missing_keys}")
        source_config = resume_checkpoint["config"]
        scalar_keys = (
            "seed", "epochs", "batch_size", "eval_batch_size", "lr",
            "pretrained_lr_scale", "weight_decay", "dropout", "model_version",
            "protein_mode", "shell_hops", "evidence_weighting",
            "sequence_cluster_weighting", "sampling_mode",
            "class_weighting", "interaction_layers", "fragment_cross_layers",
            "interaction_module", "ot_epsilon", "ot_iterations",
            "ot_unbalanced", "ot_rho", "ot_temperature", "ot_hybrid_init",
            "ot_checkpoint", "use_hop_morgan", "hop_morgan_hidden",
            "hop_morgan_train_dir", "hop_morgan_validation_dir",
            "use_ligunity", "ligunity_hidden", "ligunity_input_dim",
            "ligunity_train_dir", "ligunity_validation_dir",
            "use_contact_mdn", "contact_aux_weight", "contact_mdn_hidden",
            "contact_topk", "contact_cache",
            "use_context_anp", "context_anp_hidden", "context_topk", "context_cache",
            "protein_latents", "lambda_cls",
            "regression_kd_weight", "classification_kd_weight",
            "predict_log_variance",
            "protein_max_residues", "three_di_key_mode", "keyness_aux_weight",
            "three_di_control", "three_di_hidden_dim", "three_di_regions",
        )
        if args.model_version == "m13":
            scalar_keys += (
                "sigma_floor",
                "initial_sigma",
                "scale_mode",
                "scale_lr_scale",
                "scale_warmup_epochs",
                "detach_scale_features",
                "kd_residual_adapter_dim",
                "decoupled_mean_scale_loss",
                "mean_mse_weight",
                "kd_huber_delta",
                "kd_mean_mse_weight",
            )
        resume_defaults = {
            "sequence_cluster_weighting": False,
            "scale_mode": "heteroscedastic",
            "scale_lr_scale": 1.0,
            "scale_warmup_epochs": 0,
            "detach_scale_features": False,
            "kd_residual_adapter_dim": 0,
            "decoupled_mean_scale_loss": False,
            "mean_mse_weight": 0.0,
            "kd_huber_delta": 0.5,
            "kd_mean_mse_weight": 0.0,
            "protein_max_residues": 128,
            "three_di_key_mode": "predicted",
            "keyness_aux_weight": 0.05,
            "three_di_control": "none",
            "three_di_hidden_dim": 128,
            "three_di_regions": 8,
        }
        mismatches = {
            key: {
                "checkpoint": source_config.get(key, resume_defaults.get(key)),
                "current": getattr(args, key),
            }
            for key in scalar_keys
            if source_config.get(key, resume_defaults.get(key)) != getattr(args, key)
        }
        path_keys = (
            "train", "validation", "graph_cache", "esm_cache", "topology_cache",
            "topology_manifest", "data_manifest", "protein_residue_cache",
            "protein_pocket_map", "protein_expected_3di_cache",
            "protein_keyness_label_cache", "protein_keyness_score_cache", "output",
        )
        for key in path_keys:
            source_value = source_config.get(key)
            current_value = getattr(args, key)
            source_resolved = Path(source_value).resolve() if source_value is not None else None
            current_resolved = current_value.resolve() if current_value is not None else None
            if source_resolved != current_resolved:
                mismatches[key] = {
                    "checkpoint": str(source_resolved),
                    "current": str(current_resolved),
                }
        if mismatches:
            raise ValueError(f"resume 配置与原训练不一致：{mismatches}")
        resume_start_epoch = int(resume_checkpoint["epoch"])
        progress_path = output_dir / "progress.json"
        if not progress_path.is_file():
            raise FileNotFoundError(f"resume 必须保留原 progress.json：{progress_path}")
        resume_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if int(resume_progress["completed_epochs"]) != resume_start_epoch:
            raise ValueError(
                "last.pt epoch 与 progress.json completed_epochs 不一致："
                f"{resume_start_epoch} != {resume_progress['completed_epochs']}"
            )
        if resume_start_epoch >= args.epochs:
            raise ValueError(
                f"checkpoint 已到 epoch {resume_start_epoch}，不小于 epochs={args.epochs}"
            )
        model.load_state_dict(resume_checkpoint["model"], strict=True)
        copied_parameter_names = set(dict(model.named_parameters()))
        initialization = {
            "mode": "exact_training_resume",
            "checkpoint": str(resume_path),
            "sha256": sha256_file(resume_path),
            "resumed_after_epoch": resume_start_epoch,
            "optimizer_restored": True,
            "scheduler_restored": "scheduler" in resume_checkpoint,
            "history_restored": True,
            "early_stopping_state_restored": True,
        }
    elif args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint.resolve(), map_location="cpu", weights_only=False)
        if args.model_version == "m12":
            assert_m12_checkpoint_allowed(checkpoint, mode="warm_start")
        if args.model_version == "m8":
            transfer = initialize_m8_from_m7(model, checkpoint["model"])
            initialization_mode = "semantic_partial_warm_start_from_m7"
        elif args.model_version == "m9":
            source_config = checkpoint.get("config", {})
            source_model_version = str(source_config.get("model_version", "m8"))
            source_train = Path(source_config["train"]).resolve()
            if source_model_version == "m8":
                if source_train != args.train.resolve():
                    if args.derived_train_manifest is None:
                        raise ValueError("M9 clean-train warm start 必须提供 derived_train_manifest")
                    lineage = json.loads(args.derived_train_manifest.resolve().read_text())
                    if Path(lineage["clean_train"]["path"]).resolve() != args.train.resolve():
                        raise ValueError("derived manifest 的 clean_train 与当前训练文件不一致")
                    if Path(lineage["parent_train"]["path"]).resolve() != source_train:
                        raise ValueError("derived manifest 的 parent_train 与 warm-start 训练集不一致")
                    if lineage["clean_train"]["sha256"] != train_hash:
                        raise ValueError("derived manifest 的 clean_train SHA 不一致")
                    if lineage["parent_train"]["sha256"] != sha256_file(source_train):
                        raise ValueError("derived manifest 的 parent_train SHA 不一致")
                transfer = initialize_m9_from_m8(model, checkpoint["model"])
                initialization_mode = (
                    "derived_clean_train_from_same_protocol_m8_backbone"
                    if source_train != args.train.resolve()
                    else "same_protocol_m8_backbone_to_m9_new_readout"
                )
            elif source_model_version == "m9":
                if data_manifest is None:
                    raise ValueError("M9→M9 warm start 必须提供 data manifest 做训练超集审计")
                warm = data_manifest.get("warm_start_source_train", {})
                if Path(warm.get("path", "")).resolve() != source_train:
                    raise ValueError("data manifest 的 warm-start source 路径不一致")
                if warm.get("sha256") != sha256_file(source_train):
                    raise ValueError("data manifest 的 warm-start source SHA 不一致")
                if not bool(warm.get("is_subset_of_train")):
                    raise ValueError("warm-start source 未被审计为新训练集子集")
                model.load_state_dict(checkpoint["model"], strict=True)
                transfer = {
                    "copied": list(dict(model.named_parameters())),
                    "random_initialized": [],
                }
                initialization_mode = "same_model_m9_warm_start_on_audited_training_superset"
            else:
                raise ValueError(f"不支持的 warm-start model_version：{source_model_version}")
        elif args.model_version == "m12":
            source_config = checkpoint.get("config", {})
            source_model_version = str(source_config.get("model_version", ""))
            if source_model_version != "m9":
                raise ValueError("M12 warm start 只允许经审计的 M10/M9 checkpoint")
            transfer = initialize_m12_from_m9(model, checkpoint["model"])
            initialization_mode = "m12_semantic_backbone_from_audited_m9"
        else:
            source_config = checkpoint.get("config", {})
            source_model_version = str(source_config.get("model_version", ""))
            if source_model_version == "m13":
                transfer = initialize_m13_from_m13(model, checkpoint["model"])
                initialization_mode = "m13_warm_start_from_m13_family"
            elif source_model_version == "m12":
                transfer = initialize_m13_from_m12(model, checkpoint["model"])
                initialization_mode = "m13_backbone_and_mean_from_m12_new_scale_branch"
            else:
                raise ValueError("M13 warm start 只允许 M12 或 M13-family checkpoint")
        copied_parameter_names = set(transfer["copied"])
        initialization = {
            "mode": initialization_mode,
            "checkpoint": str(args.init_checkpoint.resolve()),
            "sha256": sha256_file(args.init_checkpoint),
            "copied_parameter_tensors": len(transfer["copied"]),
            "random_parameter_tensors": len(transfer["random_initialized"]),
            "copied": transfer["copied"],
            "random_initialized": transfer["random_initialized"],
        }
    model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    scale_parameters = (
        list(model.module.head.scale_parameters())
        if args.model_version == "m13"
        else []
    )
    if args.pretrained_lr_scale == 1.0:
        optimizer_groups = [{"params": list(model.parameters()), "lr": args.lr}]
    else:
        new_parameters = []
        pretrained_parameters = []
        for name, parameter in model.module.named_parameters():
            if name in copied_parameter_names:
                pretrained_parameters.append(parameter)
            else:
                new_parameters.append(parameter)
        optimizer_groups = []
        if new_parameters:
            optimizer_groups.append(
                {"params": new_parameters, "lr": args.lr, "group_name": "m8_new"}
            )
        if pretrained_parameters:
            optimizer_groups.append(
                {
                    "params": pretrained_parameters,
                    "lr": args.lr * args.pretrained_lr_scale,
                    "group_name": "transferred",
                }
            )
    if args.model_version == "m13" and args.scale_lr_scale != 1.0:
        scale_parameter_ids = {id(parameter) for parameter in scale_parameters}
        filtered_groups = []
        for group in optimizer_groups:
            filtered = [
                parameter
                for parameter in group["params"]
                if id(parameter) not in scale_parameter_ids
            ]
            if filtered:
                filtered_groups.append({**group, "params": filtered})
        optimizer_groups = filtered_groups + [
            {
                "params": scale_parameters,
                "lr": args.lr * args.scale_lr_scale,
                "group_name": "m13_scale",
            }
        ]
    optimizer = build_optimizer(optimizer_groups, args)
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )
    if resume_checkpoint is not None:
        if "scheduler" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
        else:
            # 旧 checkpoint 在 scheduler.step() 之后保存了 optimizer LR，但未保存
            # scheduler state。保持该 LR，并把调度器游标恢复到已完成的全局 epoch。
            scheduler.last_epoch = resume_start_epoch
            scheduler._step_count = resume_start_epoch + 1
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]

    endpoint_values = np.asarray(
        [0 if str(value).upper() == "KI" else 1 for value in train_dataset.columns["standard_type"]],
        dtype=np.int64,
    )[train_indices]
    nonconflict = ~np.asarray(train_dataset.columns["four_class_conflict"], dtype=bool)[train_indices]
    if args.model_version in {"m12", "m13"}:
        labels = ordinal_five_classes(
            np.asarray(train_dataset.columns["delta_pactivity"], dtype=np.float64)[train_indices]
        )
        class_count = 5
        counts = np.stack(
            [
                np.bincount(
                    labels[nonconflict & (endpoint_values == endpoint)],
                    minlength=class_count,
                )
                for endpoint in range(2)
            ]
        )
        if np.any(counts == 0):
            raise RuntimeError(f"M12/M13 train 的端点五级标签存在空类：{counts.tolist()}")
        class_weights = (
            np.ones((2, class_count), dtype=np.float64)
            if args.model_version == "m13"
            else np.minimum(
                counts.sum(axis=1, keepdims=True) / (class_count * counts), 10.0
            )
            if args.class_weighting == "inverse"
            else np.ones((2, class_count), dtype=np.float64)
        )
    else:
        labels = np.asarray(
            [FOUR_CLASS_NAMES.index(str(value)) for value in train_dataset.columns["activity_four_class"]]
        )[train_indices]
        nonconflict &= np.asarray(train_dataset.columns["delta_pactivity"], dtype=np.float64)[train_indices] != 0.0
        class_count = 4
        counts = np.bincount(labels[nonconflict], minlength=class_count)
        class_weights = (
            np.minimum(len(labels[nonconflict]) / (class_count * counts), 10.0)
            if args.class_weighting == "inverse"
            else np.ones(class_count, dtype=np.float64)
        )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    sampling_probabilities: np.ndarray | None = None
    sampling_input: dict[str, Any] | None = None
    if args.sampling_mode == "balanced-tail":
        sampling_table = pq.read_table(
            args.sampling_weights.resolve(),
            columns=["evidence_id", "sampling_probability"],
        ).to_pydict()
        lookup = {
            str(key): float(value)
            for key, value in zip(
                sampling_table["evidence_id"], sampling_table["sampling_probability"]
            )
        }
        train_ids = [str(train_dataset.columns["evidence_id"][index]) for index in train_indices]
        if set(train_ids) != set(lookup) or len(lookup) != len(train_ids):
            raise ValueError("sampling weights 与训练 evidence_id 不是严格一一对应")
        sampling_probabilities = np.asarray([lookup[value] for value in train_ids], dtype=np.float64)
        if not np.isfinite(sampling_probabilities).all() or np.any(sampling_probabilities <= 0):
            raise ValueError("sampling probability 必须为有限正数")
        sampling_probabilities /= sampling_probabilities.sum()
        sampling_input = {
            "path": str(args.sampling_weights.resolve()),
            "sha256": sha256_file(args.sampling_weights),
            "effective_sample_size": float(1.0 / np.square(sampling_probabilities).sum()),
            "minimum": float(sampling_probabilities.min()),
            "maximum": float(sampling_probabilities.max()),
        }
    if resume_progress is None:
        best_r2 = -math.inf
        best_selection_score = -math.inf
        best_epoch = 0
        best_class_macro_f1 = -math.inf
        best_class_epoch = 0
        best_joint_score = -math.inf
        best_joint_epoch = 0
        best_cold_score = -math.inf
        best_cold_epoch = 0
        stale = 0
        cold_stale = 0
        history = []
    else:
        def _finite_or(value: Any, default: float) -> float:
            return default if value is None else float(value)

        best_r2 = _finite_or(resume_progress["best_validation_r2"], 0.0)
        best_selection_score = _finite_or(
            resume_progress.get("best_selection_score"), best_r2
        )
        best_epoch = int(resume_progress["best_epoch"])
        best_class_macro_f1 = _finite_or(
            resume_progress["best_classification_macro_f1"], -math.inf
        )
        best_class_epoch = int(resume_progress["best_classification_epoch"])
        best_joint_score = _finite_or(
            resume_progress.get("best_joint_score"), -math.inf
        )
        best_joint_epoch = int(resume_progress.get("best_joint_epoch", 0))
        best_cold_score = _finite_or(
            resume_progress.get("best_cold_score"), -math.inf
        )
        best_cold_epoch = int(resume_progress.get("best_cold_epoch", 0))
        stale = resume_start_epoch - best_epoch
        cold_stale = resume_start_epoch - best_cold_epoch
        history = list(resume_progress["history"])
    sampler_manifests = []
    started = time.time()
    train_sampler = MutableIndexSampler()
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.workers,
        collate_fn=collate_m8,
        persistent_workers=args.workers > 0,
        pin_memory=True,
    )

    for epoch in range(resume_start_epoch + 1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        scale_warmup_active = (
            args.model_version == "m13" and epoch <= args.scale_warmup_epochs
        )
        if args.sampling_mode == "uniform":
            order = train_indices.copy()
            random.Random(f"m8-epoch|{args.seed}|{epoch}").shuffle(order)
        else:
            generator = np.random.default_rng(args.seed + epoch * 1_000_003)
            chosen = generator.choice(
                len(train_indices),
                size=len(train_indices),
                replace=True,
                p=sampling_probabilities,
            )
            order = [train_indices[int(position)] for position in chosen]
        local_indices = order[rank::world_size]
        sizes = [len(order[index::world_size]) for index in range(world_size)]
        if len(set(math.ceil(size / args.batch_size) for size in sizes)) != 1:
            raise RuntimeError(f"各 rank optimizer step 不平衡：{sizes}")
        if rank == 0:
            writer = (
                write_epoch_sampler
                if args.sampling_mode == "uniform"
                else write_resampled_epoch_sampler
            )
            sampler_manifests.append(
                writer(
                    output_dir / "sampler" / f"epoch-{epoch:03d}.parquet",
                    train_dataset, order, epoch, args.seed, world_size,
                )
            )
        train_sampler.set_indices(local_indices)
        model.train()
        loss_sum = torch.zeros(4, device=device)
        optimizer.zero_grad(set_to_none=True)
        shuffle_generator = torch.Generator(device=device)
        shuffle_generator.manual_seed(args.seed + epoch * 7919)
        for batch in loader:
            batch = device_batch(batch, device)
            if args.protein_target_shuffle_prob > 0.0:
                _shuffle_protein_targets_(
                    batch,
                    args.protein_target_shuffle_prob,
                    device,
                    shuffle_generator,
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(model_batch_m8(batch))
                mask = batch["class_mask"]
                sample_weight = batch["sample_weight"] if args.evidence_weighting else None
                if args.model_version == "m13":
                    if prediction.log_variance is None:
                        raise RuntimeError("M13 必须输出 log_variance")
                    if args.decoupled_mean_scale_loss:
                        mean_loss, scale_loss = (
                            endpoint_balanced_decoupled_mean_scale_loss(
                                prediction.regression,
                                prediction.log_variance,
                                batch["delta"],
                                batch["endpoint"],
                                sample_weight=sample_weight,
                                kd_weight=args.regression_kd_weight,
                                mean_mse_weight=args.mean_mse_weight,
                                kd_huber_delta=args.kd_huber_delta,
                                kd_mean_mse_weight=args.kd_mean_mse_weight,
                            )
                        )
                        regression_loss = mean_loss + scale_loss
                    else:
                        regression_loss = endpoint_balanced_gaussian_nll_loss(
                            prediction.regression,
                            prediction.log_variance,
                            batch["delta"],
                            batch["endpoint"],
                            sample_weight=sample_weight,
                            kd_weight=args.regression_kd_weight,
                        )
                    classification_loss = prediction.regression.new_zeros(())
                elif args.model_version == "m12":
                    regression_loss = endpoint_balanced_huber_loss(
                        prediction.regression,
                        batch["delta"],
                        batch["endpoint"],
                        sample_weight=sample_weight,
                        kd_weight=args.regression_kd_weight,
                        huber_delta=0.5,
                    )
                    classification_loss = endpoint_balanced_classification_loss(
                        prediction.logits,
                        batch["class_label"],
                        batch["endpoint"],
                        mask=mask,
                        sample_weight=sample_weight,
                        endpoint_class_weights=class_weights_tensor,
                        kd_weight=args.classification_kd_weight,
                    )
                else:
                    regression_losses = F.huber_loss(
                        prediction.regression.float(), batch["delta"], delta=0.5,
                        reduction="none",
                    )
                    regression_loss = (
                        (regression_losses * batch["sample_weight"]).sum()
                        / batch["sample_weight"].sum()
                        if args.evidence_weighting
                        else regression_losses.mean()
                    )
                    classification_losses = F.cross_entropy(
                        prediction.logits[mask].float(),
                        batch["class_label"][mask],
                        weight=class_weights_tensor,
                        reduction="none",
                    )
                    classification_loss = (
                        (classification_losses * batch["sample_weight"][mask]).sum()
                        / batch["sample_weight"][mask].sum()
                        if args.evidence_weighting
                        else classification_losses.mean()
                    )
                loss = regression_loss + args.lambda_cls * classification_loss
                aux_loss = getattr(prediction, "aux_loss", None)
                if aux_loss is not None:
                    aux_weight = (
                        args.contact_aux_weight
                        if args.use_contact_mdn
                        else args.keyness_aux_weight
                    )
                    loss = loss + aux_weight * aux_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("M8 loss 出现 NaN/Inf")
            loss.backward()
            if scale_warmup_active:
                for parameter in scale_parameters:
                    parameter.grad = None
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            loss_sum += torch.tensor(
                [float(loss.detach()), float(regression_loss.detach()), float(classification_loss.detach()), 1],
                device=device,
            )
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        metrics, antisymmetry = evaluate(
            model.module, validation_dataset, validation_indices, args, device, rank, world_size
        )
        peak_allocated = torch.tensor(
            torch.cuda.max_memory_allocated(device), dtype=torch.float64, device=device
        )
        peak_reserved = torch.tensor(
            torch.cuda.max_memory_reserved(device), dtype=torch.float64, device=device
        )
        dist.all_reduce(peak_allocated, op=dist.ReduceOp.MAX)
        dist.all_reduce(peak_reserved, op=dist.ReduceOp.MAX)
        scheduler.step()
        if rank == 0:
            row = {
                "epoch": epoch,
                "train_loss": float(loss_sum[0] / loss_sum[3]),
                "train_regression_loss": float(loss_sum[1] / loss_sum[3]),
                "train_classification_loss": float(loss_sum[2] / loss_sum[3]),
                "lr": optimizer.param_groups[0]["lr"],
                "learning_rates": {
                    str(group.get("group_name", f"group_{index}")): group["lr"]
                    for index, group in enumerate(optimizer.param_groups)
                },
                "peak_cuda_memory_allocated_gib": float(peak_allocated.item() / 1024**3),
                "peak_cuda_memory_reserved_gib": float(peak_reserved.item() / 1024**3),
                "scale_warmup_active": scale_warmup_active,
                "validation": metrics,
                "utc": utc_now(),
            }
            history.append(row)
            current_r2 = (
                metrics["selection"]["regression_balanced_r2"]
                if args.model_version in {"m12", "m13"}
                else metrics["regression"]["r2"]
            )
            if args.model_version == "m13":
                current_selection_score = -metrics["selection"][
                    "probabilistic_balanced_nll"
                ]
                selection_metric = "negative_endpoint_balanced_gaussian_nll"
            else:
                current_selection_score = current_r2
                selection_metric = "regression_balanced_r2" if args.model_version == "m12" else "r2"
            cold_selection_metric = args.selection_metric
            cold_selection_score: float | None = None
            cluster_selection = metrics["selection"].get("cluster")
            if cold_selection_metric != "auto":
                if cold_selection_metric == "probabilistic_nll":
                    if args.model_version != "m13":
                        raise ValueError(
                            "probabilistic_nll 选模只适用于 M13"
                        )
                    cold_selection_score = -metrics["selection"][
                        "probabilistic_balanced_nll"
                    ]
                elif cold_selection_metric in {
                    "cluster_macro_r2",
                    "cluster_median_r2",
                    "hybrid",
                }:
                    if cluster_selection is None:
                        raise RuntimeError(
                            "cluster 选模要求 validation 数据包含 sequence_cluster 列"
                        )
                    field = (
                        "median_r2"
                        if cold_selection_metric == "cluster_median_r2"
                        else "macro_r2"
                    )
                    if args.model_version in {"m12", "m13"}:
                        cluster_value = cluster_selection.get(
                            f"endpoint_{field}", float("nan")
                        )
                    else:
                        cluster_value = cluster_selection.get(field, float("nan"))
                    cold_selection_score = float(cluster_value)
                    if cold_selection_metric == "hybrid":
                        cold_selection_score = float(
                            0.7 * cold_selection_score + 0.3 * current_r2
                        ) if math.isfinite(cold_selection_score) else -math.inf
                    if (
                        args.require_nonnegative_global_r2
                        and math.isfinite(cold_selection_score)
                        and current_r2 < 0.0
                    ):
                        cold_selection_score = -math.inf
                if not math.isfinite(cold_selection_score):
                    cold_selection_score = -math.inf
            current_class_macro_f1 = (
                metrics["selection"]["classification_balanced_macro_f1"]
                if args.model_version in {"m12", "m13"}
                else metrics["classification_nonconflict"]["macro_f1"]
            )
            current_joint = (
                metrics["selection"]["joint_balanced_score"]
                if args.model_version in {"m12", "m13"}
                else 0.5 * current_r2 + 0.5 * current_class_macro_f1
            )
            console_row = {
                "epoch": epoch,
                "train_loss": row["train_loss"],
                "validation_selection_score": current_selection_score,
                "validation_selection_metric": selection_metric,
                "validation_selection_r2": current_r2,
                "validation_mae": metrics["regression"]["mae"],
                "validation_classification_selection_macro_f1": current_class_macro_f1,
                "validation_joint_score": current_joint,
                "peak_cuda_memory_reserved_gib": row["peak_cuda_memory_reserved_gib"],
                "antisymmetry": antisymmetry,
                "scale_warmup_active": scale_warmup_active,
            }
            if cold_selection_score is not None:
                console_row["validation_cold_selection_score"] = cold_selection_score
                console_row["validation_cold_selection_metric"] = cold_selection_metric
                console_row["validation_cold_cluster_macro_r2"] = (
                    cluster_selection.get("macro_r2")
                    if cluster_selection is not None
                    else None
                )
                console_row["validation_cold_cluster_median_r2"] = (
                    cluster_selection.get("median_r2")
                    if cluster_selection is not None
                    else None
                )
                console_row["validation_cold_cluster_win_rate"] = (
                    cluster_selection.get("win_rate")
                    if cluster_selection is not None
                    else None
                )
            if args.model_version in {"m12", "m13"}:
                console_row["validation_ki_r2"] = metrics["endpoints"]["Ki"]["regression"]["r2"]
                console_row["validation_kd_r2"] = metrics["endpoints"]["Kd"]["regression"]["r2"]
                console_row["validation_ki_mae"] = metrics["endpoints"]["Ki"]["regression"]["mae"]
                console_row["validation_kd_mae"] = metrics["endpoints"]["Kd"]["regression"]["mae"]
            if args.model_version == "m13":
                console_row["validation_balanced_gaussian_nll"] = metrics[
                    "selection"
                ]["probabilistic_balanced_nll"]
                console_row["validation_coverage_80"] = metrics[
                    "probabilistic_regression"
                ]["coverage_80"]
                console_row["validation_coverage_95"] = metrics[
                    "probabilistic_regression"
                ]["coverage_95"]
                for endpoint_name in ("Ki", "Kd"):
                    endpoint_probability = metrics["endpoints"][endpoint_name][
                        "probabilistic_regression"
                    ]
                    prefix = endpoint_name.lower()
                    console_row[f"validation_{prefix}_gaussian_nll"] = (
                        endpoint_probability["gaussian_nll"]
                    )
                    console_row[f"validation_{prefix}_mean_sigma"] = (
                        endpoint_probability["mean_standard_deviation"]
                    )
            print(json.dumps(console_row, ensure_ascii=False), flush=True)
            saved = {
                "schema_version": "1.0.0",
                "model": model.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "config": vars(args),
                "metrics": metrics,
                "class_counts": counts.tolist(),
                "class_weights": class_weights.tolist(),
            }
            torch.save(saved, output_dir / "last.pt")
            if current_r2 > best_r2 + 0.001:
                best_r2 = current_r2
                if args.model_version in {"m12", "m13"}:
                    torch.save(saved, output_dir / "best_regression.pt")
            selection_tolerance = 1e-4 if args.model_version == "m13" else 0.001
            if current_selection_score > best_selection_score + selection_tolerance:
                best_selection_score = current_selection_score
                best_epoch = epoch
                stale = 0
                torch.save(saved, output_dir / "best.pt")
            else:
                stale += 1
            if cold_selection_score is not None:
                cold_selection_tolerance = (
                    1e-4 if args.model_version == "m13" else 0.001
                )
                if (
                    cold_selection_score
                    > best_cold_score + cold_selection_tolerance
                ):
                    best_cold_score = cold_selection_score
                    best_cold_epoch = epoch
                    cold_stale = 0
                    torch.save(saved, output_dir / args.cold_checkpoint_name)
                else:
                    cold_stale += 1
            if current_class_macro_f1 > best_class_macro_f1 + 0.001:
                best_class_macro_f1 = current_class_macro_f1
                best_class_epoch = epoch
                torch.save(saved, output_dir / "best_classification.pt")
            if current_joint > best_joint_score + 0.001:
                best_joint_score = current_joint
                best_joint_epoch = epoch
                torch.save(saved, output_dir / "best_joint.pt")
            atomic_write_json(
                output_dir / "progress.json",
                {
                    "schema_version": "1.0.0",
                    "status": "running",
                    "model_name": model.module.__class__.__name__,
                    "completed_epochs": epoch,
                    "best_epoch": best_epoch,
                    "best_validation_r2": best_r2,
                    "best_selection_score": best_selection_score,
                    "best_selection_metric": selection_metric,
                    "best_cold_epoch": best_cold_epoch,
                    "best_cold_score": best_cold_score,
                    "best_cold_metric": cold_selection_metric,
                    "cold_checkpoint": (
                        str(output_dir / args.cold_checkpoint_name)
                        if cold_selection_metric != "auto"
                        else None
                    ),
                    "best_classification_epoch": best_class_epoch,
                    "best_classification_macro_f1": best_class_macro_f1,
                    "best_joint_epoch": best_joint_epoch,
                    "best_joint_score": best_joint_score,
                    "resumed_from_epoch": resume_start_epoch
                    if resume_checkpoint is not None
                    else None,
                    "history": history,
                    "updated_utc": utc_now(),
                },
            )
            metrics_log_path = output_dir / "metrics.jsonl"
            with metrics_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            if cold_selection_metric != "auto":
                stop = epoch >= args.min_epochs and cold_stale >= args.patience
            else:
                stop = epoch >= args.min_epochs and stale >= args.patience
        else:
            stop = False
        flag = torch.tensor(int(stop), device=device)
        dist.broadcast(flag, src=0)
        dist.barrier()
        if flag.item():
            break

    local_parameter_hash = model_state_sha256(model.module)
    parameter_hashes = [None for _ in range(world_size)]
    dist.all_gather_object(parameter_hashes, local_parameter_hash)
    if len(set(parameter_hashes)) != 1:
        raise RuntimeError(f"DDP rank 参数哈希不一致：{parameter_hashes}")
    if rank == 0:
        best = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
        summary = {
            "schema_version": "1.0.0",
            "status": "smoke" if args.smoke_rows else "completed_frozen_data",
            "model_name": model.module.__class__.__name__,
            "created_utc": utc_now(),
            "elapsed_seconds": time.time() - started,
            "world_size": world_size,
            "ddp_rank_parameter_sha256": parameter_hashes,
            "ddp_parameters_identical": True,
            "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "inputs": {
                "train_sha256": train_hash,
                "validation_sha256": validation_hash,
                "topology_manifest_sha256": sha256_file(args.topology_manifest),
                "data_manifest_sha256": sha256_file(args.data_manifest)
                if args.data_manifest is not None
                else None,
                "protein_pocket_map_sha256": sha256_file(args.protein_pocket_map)
                if args.protein_pocket_map is not None
                else None,
            },
            "data_mutation": False,
            "development_protocol": "same_distribution_iid_validation",
            "capability_tests_used_for_selection": False,
            "protein_token_mode": args.protein_mode,
            "protein_pocket_coverage": (
                {
                    "train_rows": int(
                        sum(
                            train_dataset.pocket_available_by_sequence[
                                str(train_dataset.columns["sequence_sha256"][index])
                            ]
                            for index in train_indices
                        )
                    ),
                    "validation_rows": int(
                        sum(
                            validation_dataset.pocket_available_by_sequence[
                                str(validation_dataset.columns["sequence_sha256"][index])
                            ]
                            for index in validation_indices
                        )
                    ),
                }
                if args.protein_mode in {"pocket", "pocket_contact"}
                else None
            ),
            "evidence_weighting": args.evidence_weighting,
            "sequence_cluster_weighting": args.sequence_cluster_weighting,
            "sequence_cluster_weighting_audit": (
                train_dataset.sequence_cluster_weighting_audit
                if args.sequence_cluster_weighting
                else None
            ),
            "sampling_mode": args.sampling_mode,
            "sampling_input": sampling_input,
            "class_weighting": args.class_weighting,
            "train_rows": len(train_indices),
            "validation_rows": len(validation_indices),
            "class_counts_nonconflict": counts.tolist(),
            "class_weights": class_weights.tolist(),
            "optimizer_parameter_groups": [
                {
                    "name": str(group.get("group_name", f"group_{index}")),
                    "parameter_elements": sum(parameter.numel() for parameter in group["params"]),
                    "initial_lr": args.lr
                    * (
                        args.pretrained_lr_scale
                        if group.get("group_name") == "transferred"
                        else args.scale_lr_scale
                        if group.get("group_name") == "m13_scale"
                        else 1.0
                    ),
                }
                for index, group in enumerate(optimizer.param_groups)
            ],
            "best_epoch": best_epoch,
            "best_selection_score": best_selection_score,
            "best_selection_metric": (
                "negative_endpoint_balanced_gaussian_nll"
                if args.model_version == "m13"
                else "regression_balanced_r2"
                if args.model_version == "m12"
                else "r2"
            ),
            "best_validation_r2": best_r2,
            "best_validation": best["metrics"],
            "best_classification_epoch": best_class_epoch,
            "best_classification_macro_f1": best_class_macro_f1,
            "best_classification_checkpoint": str(output_dir / "best_classification.pt"),
            "best_classification_checkpoint_sha256": sha256_file(output_dir / "best_classification.pt"),
            "best_joint_epoch": best_joint_epoch,
            "best_joint_score": best_joint_score,
            "best_joint_checkpoint": str(output_dir / "best_joint.pt"),
            "best_joint_checkpoint_sha256": sha256_file(output_dir / "best_joint.pt"),
            "best_cold_epoch": best_cold_epoch,
            "best_cold_score": best_cold_score,
            "best_cold_metric": args.selection_metric,
            "best_cold_checkpoint": (
                str(output_dir / args.cold_checkpoint_name)
                if (output_dir / args.cold_checkpoint_name).exists()
                else None
            ),
            "best_cold_checkpoint_sha256": (
                sha256_file(output_dir / args.cold_checkpoint_name)
                if (output_dir / args.cold_checkpoint_name).exists()
                else None
            ),
            "history": history,
            "sampler_manifests": sampler_manifests,
            "best_checkpoint": str(output_dir / "best.pt"),
            "best_checkpoint_sha256": sha256_file(output_dir / "best.pt"),
            "initialization": initialization,
            "heads": {
                "classification": {
                    "classes": list(ORDINAL_FIVE_CLASS_NAMES if args.model_version in {"m12", "m13"} else FOUR_CLASS_NAMES),
                    "swap_permutation": list(ORDINAL_FIVE_SWAP_PERMUTATION if args.model_version in {"m12", "m13"} else (3, 2, 1, 0)),
                    "endpoint_balanced": args.model_version in {"m12", "m13"},
                    "source": "normal_cdf_mass" if args.model_version == "m13" else "independent_logits",
                },
                "regression": {
                    "target": "canonical_B_minus_A_delta_pActivity",
                    "metrics": ["mae", "r2", "rmse", "spearman"],
                    "architecture": "single_endpoint_conditioned_gaussian_distribution" if args.model_version == "m13" else "shared_baseline_plus_Ki_Kd_residual" if args.model_version == "m12" else "single_shared_head",
                    "scale_mode": args.scale_mode if args.model_version == "m13" else None,
                    "detach_scale_features": (
                        args.detach_scale_features
                        if args.model_version == "m13"
                        else None
                    ),
                    "kd_residual_adapter_dim": (
                        args.kd_residual_adapter_dim
                        if args.model_version == "m13"
                        else None
                    ),
                    "decoupled_mean_scale_loss": (
                        args.decoupled_mean_scale_loss
                        if args.model_version == "m13"
                        else None
                    ),
                    "mean_mse_weight": (
                        args.mean_mse_weight
                        if args.model_version == "m13"
                        else None
                    ),
                    "kd_huber_delta": (
                        args.kd_huber_delta
                        if args.model_version == "m13"
                        else None
                    ),
                    "kd_mean_mse_weight": (
                        args.kd_mean_mse_weight
                        if args.model_version == "m13"
                        else None
                    ),
                },
            },
            "test_evaluation": "not_performed_test_sealed" if args.model_version in {"m12", "m13"} else "not_performed_old_test_retired",
        }
        atomic_write_json(output_dir / "summary.json", summary)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
