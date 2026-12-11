"""M8 冻结数据读取与 topology-aware batch 组装。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Sampler

from .m8_topology_cache import FragmentTopology, M8TopologyCache


_PROCESS_TOPOLOGY_CACHES: dict[str, M8TopologyCache] = {}
_PROCESS_COMPRESSED_PROTEINS: dict[tuple[str, int], Tensor] = {}


class MutableIndexSampler(Sampler[int]):
    """Reuse one DataLoader while replacing its deterministic epoch order."""

    def __init__(self, indices: list[int] | None = None) -> None:
        self._indices = list(indices or [])

    def set_indices(self, indices: list[int]) -> None:
        self._indices = list(indices)

    def __iter__(self):
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def _topology_cache(path: str) -> M8TopologyCache:
    if path not in _PROCESS_TOPOLOGY_CACHES:
        _PROCESS_TOPOLOGY_CACHES[path] = M8TopologyCache(path, readonly=True)
    return _PROCESS_TOPOLOGY_CACHES[path]


def attach_m8_topology(
    item: dict[str, Any],
    *,
    topology_cache_path: str,
    source_parent: str,
    destination_parent: str,
) -> dict[str, Any]:
    """给兼容 M7 的 item 附加原子拓扑和替换 fragment mask。"""
    cache = _topology_cache(topology_cache_path)
    source = cache.get(source_parent, item["context"], item["source_fragment"])
    destination = cache.get(
        destination_parent, item["context"], item["destination_fragment"]
    )
    if source.atom_count != item["source_tokens"].shape[0]:
        raise ValueError("source GraphMVP token 与 RDKit parent 原子数不一致")
    if destination.atom_count != item["destination_tokens"].shape[0]:
        raise ValueError("destination GraphMVP token 与 RDKit parent 原子数不一致")
    item["source_topology"] = source
    item["destination_topology"] = destination
    return item


def _pad_tokens(values: list[Tensor]) -> tuple[Tensor, Tensor]:
    maximum = max(value.shape[0] for value in values)
    result = torch.zeros(
        (len(values), maximum, values[0].shape[1]), dtype=values[0].dtype
    )
    mask = torch.zeros((len(values), maximum), dtype=torch.bool)
    for index, value in enumerate(values):
        result[index, : value.shape[0]] = value
        mask[index, : value.shape[0]] = True
    return result, mask


def _pad_vectors(
    values: list[Tensor], fill_value: float | int, *, dtype: torch.dtype = torch.float32
) -> tuple[Tensor, Tensor]:
    maximum = max(value.shape[0] for value in values)
    result = torch.full((len(values), maximum), fill_value, dtype=dtype)
    mask = torch.zeros((len(values), maximum), dtype=torch.bool)
    for index, value in enumerate(values):
        size = value.shape[0]
        result[index, :size] = value.to(dtype)
        mask[index, :size] = True
    return result, mask


def compress_residue_tokens(tokens: Tensor, maximum: int = 128) -> Tensor:
    """按连续序列分箱做均值池化，保留全序列位置顺序并限制注意力成本。"""
    if tokens.ndim != 2 or tokens.shape[0] < 1:
        raise ValueError("residue tokens 必须是非空二维张量")
    if maximum < 2:
        raise ValueError("maximum 必须至少为 2")
    if tokens.shape[0] <= maximum:
        return tokens
    boundaries = torch.linspace(0, tokens.shape[0], maximum + 1, dtype=torch.float64)
    boundaries = boundaries.floor().long()
    return torch.stack(
        [tokens[boundaries[index] : boundaries[index + 1]].mean(dim=0) for index in range(maximum)]
    )


def select_pocket_residue_tokens(
    tokens: Tensor,
    residue_indices: list[int],
    *,
    radius: int = 2,
    maximum: int = 64,
) -> Tensor:
    """Select 1-based ligand-site residues plus sequence neighbors in stable order."""
    if tokens.ndim != 2 or tokens.shape[0] < 1:
        raise ValueError("residue tokens 必须是非空二维张量")
    if radius < 0 or maximum < 2:
        raise ValueError("pocket radius 必须非负且 maximum 至少为 2")
    selected = sorted(
        {
            index - 1 + offset
            for index in residue_indices
            for offset in range(-radius, radius + 1)
            if 0 <= index - 1 + offset < tokens.shape[0]
        }
    )
    if not selected:
        raise ValueError("pocket residue indices 没有落在蛋白序列范围内")
    return compress_residue_tokens(tokens[selected], maximum=maximum)


def _pack_topologies(
    values: list[FragmentTopology], padded_length: int
) -> tuple[Tensor, Tensor, Tensor]:
    fragment_mask = torch.zeros((len(values), padded_length), dtype=torch.bool)
    edge_indices: list[Tensor] = []
    edge_attributes: list[Tensor] = []
    for batch_index, topology in enumerate(values):
        fragment_mask[batch_index, : topology.atom_count] = topology.fragment_mask
        if topology.edge_index.shape[1]:
            edge_indices.append(topology.edge_index + batch_index * padded_length)
            edge_attributes.append(topology.edge_attr)
    edge_index = (
        torch.cat(edge_indices, dim=1)
        if edge_indices
        else torch.empty((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.cat(edge_attributes, dim=0)
        if edge_attributes
        else torch.empty((0, 2), dtype=torch.long)
    )
    return fragment_mask, edge_index, edge_attr


def collate_m8(items: list[dict[str, Any]]) -> dict[str, Any]:
    source_tokens, source_mask = _pad_tokens(
        [item["source_tokens"] for item in items]
    )
    destination_tokens, destination_mask = _pad_tokens(
        [item["destination_tokens"] for item in items]
    )
    source_fragment_mask, source_edge_index, source_edge_attr = _pack_topologies(
        [item["source_topology"] for item in items], source_tokens.shape[1]
    )
    destination_fragment_mask, destination_edge_index, destination_edge_attr = (
        _pack_topologies(
            [item["destination_topology"] for item in items],
            destination_tokens.shape[1],
        )
    )
    if "protein_residue_tokens" in items[0]:
        if items[0].get("protein_tokens_precompressed", False):
            compressed = [item["protein_residue_tokens"] for item in items]
        else:
            compressed = []
            for item in items:
                key = (str(item["sequence_sha256"]), 128)
                if key not in _PROCESS_COMPRESSED_PROTEINS:
                    _PROCESS_COMPRESSED_PROTEINS[key] = compress_residue_tokens(
                        item["protein_residue_tokens"], maximum=128
                    )
                compressed.append(_PROCESS_COMPRESSED_PROTEINS[key])
        protein_tokens, protein_mask = _pad_tokens(
            compressed
        )
    else:
        protein_tokens = torch.stack(
            [
                torch.stack([item["protein_mean"], item["protein_max"]])
                for item in items
            ]
        )
        protein_mask = torch.ones((len(items), 2), dtype=torch.bool)
    result_protein_3di: dict[str, Any] = {}
    if "protein_expected_3di_tokens" in items[0]:
        expected_tokens, expected_mask = _pad_tokens(
            [item["protein_expected_3di_tokens"] for item in items]
        )
        result_protein_3di["protein_expected_3di_tokens"] = expected_tokens
        result_protein_3di["protein_expected_3di_mask"] = expected_mask
    if "protein_keyness" in items[0]:
        keyness_scores, _ = _pad_vectors(
            [item["protein_keyness"] for item in items], 0.0, dtype=torch.float32
        )
        keyness_labels, _ = _pad_vectors(
            [item["keyness_labels"] for item in items], 255, dtype=torch.long
        )
        keyness_mask, _ = _pad_vectors(
            [item["keyness_mask"] for item in items], 0, dtype=torch.bool
        )
        result_protein_3di.update(
            {
                "protein_keyness": keyness_scores,
                "keyness_labels": keyness_labels,
                "keyness_mask": keyness_mask,
            }
        )
    if "pocket_tokens" in items[0]:
        maximum_pocket = max(item["pocket_tokens"].shape[0] for item in items)
        pocket_tokens = items[0]["pocket_tokens"].new_zeros(
            (len(items), maximum_pocket, items[0]["pocket_tokens"].shape[1])
        )
        pocket_mask = torch.zeros(
            (len(items), maximum_pocket), dtype=torch.bool
        )
        pocket_contact = torch.zeros(
            (len(items), maximum_pocket, maximum_pocket), dtype=torch.long
        )
        for index, item in enumerate(items):
            size = item["pocket_tokens"].shape[0]
            pocket_tokens[index, :size] = item["pocket_tokens"]
            pocket_mask[index, :size] = item["pocket_mask"].bool()
            pocket_contact[index, :size, :size] = item["pocket_contact"].long()
        result_pocket = {
            "pocket_tokens": pocket_tokens,
            "pocket_mask": pocket_mask,
            "pocket_contact": pocket_contact,
            "pocket_available": torch.tensor(
                [bool(item.get("pocket_available", True)) for item in items],
                dtype=torch.bool,
            ),
        }
    else:
        result_pocket = {}

    psichic_keys = [
        key
        for key in (
            "psichic_prot_a",
            "psichic_prot_b",
            "psichic_fp_a",
            "psichic_fp_b",
            "psichic_available_a",
            "psichic_available_b",
        )
        if key in items[0]
    ]
    result_psichic = {
        key: torch.stack([item[key] for item in items]) for key in psichic_keys
    }

    result = {
        "indices": [item["index"] for item in items],
        "evidence_ids": [item["evidence_id"] for item in items],
        "source_tokens": source_tokens,
        "source_mask": source_mask,
        "source_fragment_mask": source_fragment_mask,
        "source_edge_index": source_edge_index,
        "source_edge_attr": source_edge_attr,
        "destination_tokens": destination_tokens,
        "destination_mask": destination_mask,
        "destination_fragment_mask": destination_fragment_mask,
        "destination_edge_index": destination_edge_index,
        "destination_edge_attr": destination_edge_attr,
        "protein_tokens": protein_tokens,
        "protein_mask": protein_mask,
        "endpoint": torch.tensor([item["endpoint"] for item in items]),
        "delta": torch.tensor([item["delta"] for item in items], dtype=torch.float32),
        "class_label": torch.tensor(
            [item["class_label"] for item in items], dtype=torch.long
        ),
        "class_mask": torch.tensor(
            [item["class_mask"] for item in items], dtype=torch.bool
        ),
        "quality_tier": [item["quality_tier"] for item in items],
        "sequence_cluster": [item["sequence_cluster"] for item in items],
        "target": [item["target"] for item in items],
    }
    result.update(result_protein_3di)
    if "sample_weight" in items[0]:
        result["sample_weight"] = torch.tensor(
            [item["sample_weight"] for item in items], dtype=torch.float32
        )
    if "protein_pocket_available" in items[0]:
        result["protein_pocket_available"] = torch.tensor(
            [item["protein_pocket_available"] for item in items], dtype=torch.bool
        )
    if "pocket_phys" in items[0]:
        result["pocket_phys"] = torch.as_tensor(
            np.stack([item["pocket_phys"] for item in items]), dtype=torch.float32
        )
    result.update(result_pocket)
    result.update(result_psichic)
    for key in (
        "hop_a", "hop_b", "morgan_context", "morgan_a", "morgan_b",
        "ligunity_prot", "ligunity_a", "ligunity_b",
    ):
        if key in items[0]:
            result[key] = torch.stack(
                [torch.as_tensor(item[key], dtype=torch.float32) for item in items]
            )
    for key in (
        "contact_lig_type_a", "contact_lig_type_b",
        "contact_lig_xyz_a", "contact_lig_xyz_b",
        "contact_lig_mask_a", "contact_lig_mask_b",
        "contact_bond_index_a", "contact_bond_index_b",
        "contact_bond_type_a", "contact_bond_type_b",
        "contact_bond_mask_a", "contact_bond_mask_b",
        "contact_available_a", "contact_available_b",
        "contact_pocket_type", "contact_pocket_xyz", "contact_pocket_mask",
        "context_tokens", "context_mask", "context_available",
    ):
        if key in items[0]:
            result[key] = torch.stack([torch.as_tensor(item[key]) for item in items])
    return result


M8_MODEL_BATCH_KEYS = {
    "source_tokens",
    "source_mask",
    "source_fragment_mask",
    "source_edge_index",
    "source_edge_attr",
    "destination_tokens",
    "destination_mask",
    "destination_fragment_mask",
    "destination_edge_index",
    "destination_edge_attr",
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
    "pocket_phys",
    "psichic_prot_a",
    "psichic_prot_b",
    "psichic_fp_a",
    "psichic_fp_b",
    "psichic_available_a",
    "psichic_available_b",
    "hop_a",
    "hop_b",
    "morgan_context",
    "morgan_a",
    "morgan_b",
    "ligunity_prot",
    "ligunity_a",
    "ligunity_b",
    "contact_lig_type_a",
    "contact_lig_type_b",
    "contact_lig_xyz_a",
    "contact_lig_xyz_b",
    "contact_lig_mask_a",
    "contact_lig_mask_b",
    "contact_bond_index_a",
    "contact_bond_index_b",
    "contact_bond_type_a",
    "contact_bond_type_b",
    "contact_bond_mask_a",
    "contact_bond_mask_b",
    "contact_available_a",
    "contact_available_b",
    "contact_pocket_type",
    "contact_pocket_xyz",
    "contact_pocket_mask",
    "context_tokens",
    "context_mask",
    "context_available",
    "endpoint",
}


def model_batch_m8(batch: dict[str, Any]) -> dict[str, Tensor]:
    return {key: batch[key] for key in M8_MODEL_BATCH_KEYS if key in batch}


def swap_model_batch_m8(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    swapped = dict(batch)
    for left, right in (
        ("source_tokens", "destination_tokens"),
        ("source_mask", "destination_mask"),
        ("source_fragment_mask", "destination_fragment_mask"),
        ("source_edge_index", "destination_edge_index"),
        ("source_edge_attr", "destination_edge_attr"),
        ("psichic_prot_a", "psichic_prot_b"),
        ("psichic_fp_a", "psichic_fp_b"),
        ("psichic_available_a", "psichic_available_b"),
        ("hop_a", "hop_b"),
        ("morgan_a", "morgan_b"),
        ("ligunity_a", "ligunity_b"),
        ("contact_lig_type_a", "contact_lig_type_b"),
        ("contact_lig_xyz_a", "contact_lig_xyz_b"),
        ("contact_lig_mask_a", "contact_lig_mask_b"),
        ("contact_bond_index_a", "contact_bond_index_b"),
        ("contact_bond_type_a", "contact_bond_type_b"),
        ("contact_bond_mask_a", "contact_bond_mask_b"),
        ("contact_available_a", "contact_available_b"),
    ):
        # PSICHIC tensors are only present in psichic_regions batches; pooled
        # and residue modes legitimately omit them.
        if left in batch and right in batch:
            swapped[left], swapped[right] = batch[right], batch[left]
    return swapped
