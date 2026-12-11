from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class TabularFeatureConfig:
    """LightGBM/TabPFN 共用的、可审计的紧凑表格特征合同。"""

    molecule_projection_dim: int = 64
    fragment_projection_dim: int = 16
    esm_projection_dim: int = 96
    kmer_projection_dim: int = 64
    projection_seed: int = 20260801

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _signs(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=size)


def signed_block_projection(
    values: np.ndarray,
    output_dim: int,
    *,
    seed: int,
) -> np.ndarray:
    """把全部输入维度确定性映射到 signed hashing blocks。

    Morgan 和 hashed k-mer 的原始索引已经近似哈希均匀。此处不拟合验证集，
    每个输入维度恰好进入一个输出桶，避免仅截取前若干维造成信息丢失。
    """

    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or output_dim <= 0 or output_dim > array.shape[1]:
        raise ValueError("signed block projection 的输入形状或输出维度非法")
    width = array.shape[1]
    padded_width = int(np.ceil(width / output_dim) * output_dim)
    if padded_width != width:
        padded = np.zeros((len(array), padded_width), dtype=np.float32)
        padded[:, :width] = array
        array = padded
    signed = array * _signs(array.shape[1], seed)[None, :]
    block_width = array.shape[1] // output_dim
    projected = signed.reshape(len(array), output_dim, block_width).sum(axis=2)
    return (projected / np.sqrt(float(block_width))).astype(np.float32, copy=False)


def project_packed_binary(
    packed: np.ndarray,
    output_dim: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    packed_array = np.asarray(packed, dtype=np.uint8)
    if packed_array.ndim != 2:
        raise ValueError("bit-packed fingerprint 必须是二维数组")
    bits = np.unpackbits(packed_array, axis=1, bitorder="big").astype(np.float32)
    return signed_block_projection(bits, output_dim, seed=seed), bits


def protein_composition(tokens: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    token_array = np.asarray(tokens, dtype=np.uint8)
    length_array = np.asarray(lengths, dtype=np.int64)
    if token_array.ndim != 2 or len(token_array) != len(length_array):
        raise ValueError("蛋白 token/length 形状不一致")
    maximum_token = int(token_array.max(initial=0))
    # 0 是 padding；保留 1..maximum_token（含 unknown 和全部氨基酸 token）。
    counts = np.stack(
        [(token_array == token).sum(axis=1) for token in range(1, maximum_token + 1)],
        axis=1,
    ).astype(np.float32)
    denominator = np.maximum(length_array, 1).astype(np.float32)[:, None]
    return counts / denominator


def _append_block(
    blocks: list[np.ndarray],
    names: list[str],
    slices: dict[str, tuple[int, int]],
    name: str,
    values: np.ndarray,
) -> None:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if blocks and len(array) != len(blocks[0]):
        raise ValueError(f"特征块 {name} 的行数不一致")
    start = sum(item.shape[1] for item in blocks)
    blocks.append(array)
    stop = start + array.shape[1]
    slices[name] = (start, stop)
    names.extend(f"{name}_{index:03d}" for index in range(array.shape[1]))


def build_protein_table(
    *,
    kmer: np.ndarray,
    tokens: np.ndarray,
    lengths: np.ndarray,
    esm: np.ndarray,
    config: TabularFeatureConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not (len(kmer) == len(tokens) == len(lengths) == len(esm)):
        raise ValueError("k-mer、token、length、ESM 蛋白顺序/行数不一致")
    esm_projected = signed_block_projection(
        esm, config.esm_projection_dim, seed=config.projection_seed + 101
    )
    kmer_projected = signed_block_projection(
        kmer, config.kmer_projection_dim, seed=config.projection_seed + 103
    )
    composition = protein_composition(tokens, lengths)
    log_length = np.log1p(np.asarray(lengths, dtype=np.float32))[:, None]
    table = {
        "esm": esm_projected,
        "kmer": kmer_projected,
        "composition": composition,
        "log_length": log_length,
    }
    return table, {
        "protein_count": len(kmer),
        "esm_input_dimension": int(np.asarray(esm).shape[1]),
        "esm_output_dimension": config.esm_projection_dim,
        "kmer_input_dimension": int(np.asarray(kmer).shape[1]),
        "kmer_output_dimension": config.kmer_projection_dim,
        "composition_dimension": int(composition.shape[1]),
    }


def build_tabular_features(
    base: Mapping[str, np.ndarray],
    edit: Mapping[str, np.ndarray],
    protein_table: Mapping[str, np.ndarray],
    config: TabularFeatureConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """从冻结 base/edit shard 构建方向可逆的联合表格特征。"""

    source_molecule, source_bits = project_packed_binary(
        base["source_fingerprint"],
        config.molecule_projection_dim,
        seed=config.projection_seed + 1,
    )
    destination_molecule, destination_bits = project_packed_binary(
        base["destination_fingerprint"],
        config.molecule_projection_dim,
        seed=config.projection_seed + 1,
    )
    molecule_delta = destination_molecule - source_molecule

    source_fragment, source_fragment_bits = project_packed_binary(
        edit["source_fragment_fingerprint"],
        config.fragment_projection_dim,
        seed=config.projection_seed + 11,
    )
    destination_fragment, destination_fragment_bits = project_packed_binary(
        edit["destination_fragment_fingerprint"],
        config.fragment_projection_dim,
        seed=config.projection_seed + 11,
    )
    context, _ = project_packed_binary(
        edit["context_fingerprint"],
        config.fragment_projection_dim,
        seed=config.projection_seed + 13,
    )
    fragment_delta = destination_fragment - source_fragment

    source_descriptors = np.asarray(base["source_descriptors"], dtype=np.float32)
    destination_descriptors = np.asarray(base["destination_descriptors"], dtype=np.float32)
    descriptor_delta = destination_descriptors - source_descriptors
    protein_index = np.asarray(base["protein_index"], dtype=np.int64)
    protein_esm = np.asarray(protein_table["esm"], dtype=np.float32)[protein_index]
    protein_kmer = np.asarray(protein_table["kmer"], dtype=np.float32)[protein_index]
    composition = np.asarray(protein_table["composition"], dtype=np.float32)[protein_index]
    log_length = np.asarray(protein_table["log_length"], dtype=np.float32)[protein_index]

    source_count = source_bits.sum(axis=1)
    destination_count = destination_bits.sum(axis=1)
    intersection = (source_bits * destination_bits).sum(axis=1)
    union = source_count + destination_count - intersection
    tanimoto = np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=np.float32),
        where=union > 0,
    )
    source_fragment_count = source_fragment_bits.sum(axis=1)
    destination_fragment_count = destination_fragment_bits.sum(axis=1)
    fragment_intersection = (source_fragment_bits * destination_fragment_bits).sum(axis=1)
    fragment_union = source_fragment_count + destination_fragment_count - fragment_intersection
    fragment_tanimoto = np.divide(
        fragment_intersection,
        fragment_union,
        out=np.ones_like(fragment_intersection, dtype=np.float32),
        where=fragment_union > 0,
    )

    blocks: list[np.ndarray] = []
    names: list[str] = []
    slices: dict[str, tuple[int, int]] = {}
    _append_block(blocks, names, slices, "molecule_source", source_molecule)
    _append_block(blocks, names, slices, "molecule_destination", destination_molecule)
    _append_block(blocks, names, slices, "molecule_delta", molecule_delta)
    _append_block(blocks, names, slices, "molecule_abs_delta", np.abs(molecule_delta))
    _append_block(blocks, names, slices, "descriptor_source", source_descriptors)
    _append_block(blocks, names, slices, "descriptor_destination", destination_descriptors)
    _append_block(blocks, names, slices, "descriptor_delta", descriptor_delta)
    _append_block(blocks, names, slices, "descriptor_abs_delta", np.abs(descriptor_delta))
    _append_block(blocks, names, slices, "fragment_source", source_fragment)
    _append_block(blocks, names, slices, "fragment_destination", destination_fragment)
    _append_block(blocks, names, slices, "fragment_delta", fragment_delta)
    _append_block(blocks, names, slices, "fragment_abs_delta", np.abs(fragment_delta))
    _append_block(blocks, names, slices, "context", context)
    _append_block(blocks, names, slices, "protein_esm", protein_esm)
    _append_block(blocks, names, slices, "protein_kmer", protein_kmer)
    _append_block(blocks, names, slices, "protein_composition", composition)
    _append_block(blocks, names, slices, "protein_log_length", log_length)
    _append_block(
        blocks,
        names,
        slices,
        "molecule_protein_interaction",
        molecule_delta * protein_esm[:, : config.molecule_projection_dim],
    )
    _append_block(
        blocks,
        names,
        slices,
        "fragment_protein_interaction",
        fragment_delta * protein_esm[:, : config.fragment_projection_dim],
    )
    scalar = np.stack(
        [
            source_count,
            destination_count,
            intersection,
            tanimoto,
            source_fragment_count,
            destination_fragment_count,
            fragment_intersection,
            fragment_tanimoto,
        ],
        axis=1,
    )
    scalar = np.concatenate(
        [scalar.astype(np.float32), np.asarray(edit["edit_scalar_features"], dtype=np.float32)],
        axis=1,
    )
    _append_block(blocks, names, slices, "scalar", scalar)

    features = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("联合表格特征包含 NaN/Inf")
    reverse_rules = {
        "swap": [
            ["molecule_source", "molecule_destination"],
            ["descriptor_source", "descriptor_destination"],
            ["fragment_source", "fragment_destination"],
        ],
        "negate": [
            "molecule_delta",
            "descriptor_delta",
            "fragment_delta",
            "molecule_protein_interaction",
            "fragment_protein_interaction",
        ],
        # scalar 内 source/destination bit counts 也需要交换。
        "scalar_swap_offsets": [[0, 1], [4, 5]],
    }
    return features, {
        "dimension": int(features.shape[1]),
        "feature_names": names,
        "slices": {key: list(value) for key, value in slices.items()},
        "reverse_rules": reverse_rules,
    }


def reverse_tabular_features(features: np.ndarray, specification: Mapping[str, Any]) -> np.ndarray:
    """按冻结 spec 生成 B→A 特征，用于精确反对称预测。"""

    result = np.asarray(features, dtype=np.float32).copy()
    slices = specification["slices"]
    rules = specification["reverse_rules"]
    for left_name, right_name in rules["swap"]:
        left = slice(*slices[left_name])
        right = slice(*slices[right_name])
        left_values = result[:, left].copy()
        result[:, left] = result[:, right]
        result[:, right] = left_values
    for name in rules["negate"]:
        target = slice(*slices[name])
        result[:, target] *= -1.0
    scalar_start, _ = slices["scalar"]
    for left_offset, right_offset in rules["scalar_swap_offsets"]:
        left = scalar_start + left_offset
        right = scalar_start + right_offset
        values = result[:, left].copy()
        result[:, left] = result[:, right]
        result[:, right] = values
    return result


def iter_slices(total: int, batch_rows: int) -> Iterable[slice]:
    if total < 0 or batch_rows <= 0:
        raise ValueError("total/batch_rows 非法")
    for start in range(0, total, batch_rows):
        yield slice(start, min(total, start + batch_rows))

