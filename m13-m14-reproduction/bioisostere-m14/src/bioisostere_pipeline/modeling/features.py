from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYXBZUO"
PAD_TOKEN = 0
UNK_TOKEN = 1
AA_TO_TOKEN = {aa: index + 2 for index, aa in enumerate(AMINO_ACIDS)}


@dataclass(frozen=True)
class MolecularFeatureConfig:
    radius: int = 2
    n_bits: int = 2048
    include_chirality: bool = True


@dataclass(frozen=True)
class ProteinFeatureConfig:
    kmer_sizes: tuple[int, ...] = (2, 3)
    hashed_dimension: int = 8192
    max_tokens: int = 2048


def _require_molecule(smiles: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit 无法解析 SMILES：{smiles!r}")
    return molecule


@lru_cache(maxsize=64)
def _morgan_generator(radius: int, n_bits: int, include_chirality: bool):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=n_bits,
        includeChirality=include_chirality,
    )


def morgan_fingerprint(
    smiles: str,
    *,
    radius: int = 2,
    n_bits: int = 2048,
    include_chirality: bool = True,
) -> np.ndarray:
    molecule = _require_molecule(smiles)
    fingerprint = _morgan_generator(radius, n_bits, include_chirality).GetFingerprint(molecule)
    return np.asarray(fingerprint, dtype=np.float32)


def pack_binary_fingerprint(fingerprint: np.ndarray) -> np.ndarray:
    """把 0/1 指纹压成 1/8 空间；bit order 固定为 big 以保证跨运行一致。"""
    values = np.asarray(fingerprint)
    if values.ndim != 1 or values.size % 8:
        raise ValueError("待压缩指纹必须是一维且长度能被 8 整除")
    if not np.isin(values, (0, 1)).all():
        raise ValueError("待压缩指纹只能包含 0/1")
    return np.packbits(values.astype(np.uint8, copy=False), bitorder="big")


def unpack_binary_fingerprints(packed: torch.Tensor, n_bits: int) -> torch.Tensor:
    """批量解压 bit-packed Morgan 指纹，避免 Python/RDKit 进入训练热路径。"""
    if packed.ndim != 2 or packed.shape[1] * 8 != n_bits:
        raise ValueError("压缩指纹形状与 n_bits 不一致")
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = packed.unsqueeze(-1).bitwise_right_shift(shifts).bitwise_and(1)
    return bits.reshape(packed.shape[0], n_bits).float()


def molecular_descriptors(smiles: str) -> np.ndarray:
    molecule = _require_molecule(smiles)
    values = np.asarray(
        [
            Descriptors.MolWt(molecule),
            Crippen.MolLogP(molecule),
            Descriptors.TPSA(molecule),
            float(Lipinski.NumHDonors(molecule)),
            float(Lipinski.NumHAcceptors(molecule)),
            float(Lipinski.NumRotatableBonds(molecule)),
            float(Lipinski.RingCount(molecule)),
            float(sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())),
        ],
        dtype=np.float32,
    )
    if not np.isfinite(values).all():
        raise ValueError(f"分子描述符包含非有限值：{smiles!r}")
    return values


def endpoint_features(
    smiles: str,
    config: MolecularFeatureConfig = MolecularFeatureConfig(),
) -> np.ndarray:
    return np.concatenate(
        [
            morgan_fingerprint(
                smiles,
                radius=config.radius,
                n_bits=config.n_bits,
                include_chirality=config.include_chirality,
            ),
            molecular_descriptors(smiles),
        ]
    ).astype(np.float32, copy=False)


def molecular_pair_features(
    source_smiles: str,
    destination_smiles: str,
    config: MolecularFeatureConfig = MolecularFeatureConfig(),
) -> np.ndarray:
    """B2/M1 的有方向成对特征。

    返回 source、destination、有方向差和绝对差。调用者反转输入时，前两块
    互换、有方向差变号、绝对差保持不变，便于显式验证方向约束。
    """
    source = endpoint_features(source_smiles, config)
    destination = endpoint_features(destination_smiles, config)
    difference = destination - source
    return np.concatenate([source, destination, difference, np.abs(difference)]).astype(
        np.float32, copy=False
    )


def split_pair_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if features.ndim != 1 or features.size % 4:
        raise ValueError("成对特征必须是一维且长度能被 4 整除")
    endpoint_dimension = features.size // 4
    return features[:endpoint_dimension], features[endpoint_dimension : 2 * endpoint_dimension]


def _stable_bucket(text: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(text.encode("ascii"), digest_size=8).digest()
    value = int.from_bytes(digest, "little", signed=False)
    return value % dimension, 1.0 if ((value >> 63) & 1) == 0 else -1.0


def hashed_kmer_features(
    sequence: str,
    *,
    kmer_sizes: Sequence[int] = (2, 3),
    dimension: int = 8192,
) -> np.ndarray:
    """固定哈希的 signed k-mer 频率，不从验证/测试拟合词表。"""
    if dimension <= 0:
        raise ValueError("hashed k-mer 维数必须为正数")
    normalized = "".join(sequence.upper().split())
    if not normalized:
        raise ValueError("蛋白序列不能为空")
    vector = np.zeros(dimension, dtype=np.float32)
    count = 0
    for k in kmer_sizes:
        if k <= 0:
            raise ValueError("k-mer 的 k 必须为正数")
        for start in range(max(0, len(normalized) - k + 1)):
            bucket, sign = _stable_bucket(f"{k}:{normalized[start:start + k]}", dimension)
            vector[bucket] += sign
            count += 1
    if count:
        vector /= np.sqrt(float(count))
    return vector


def tokenize_protein(
    sequence: str,
    *,
    max_tokens: int = 2048,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | bool]]:
    normalized = "".join(sequence.upper().split())
    if not normalized:
        raise ValueError("蛋白序列不能为空")
    if max_tokens <= 0:
        raise ValueError("max_tokens 必须为正数")
    truncated = len(normalized) > max_tokens
    retained = normalized[:max_tokens]
    tokens = np.zeros(max_tokens, dtype=np.int64)
    mask = np.zeros(max_tokens, dtype=np.bool_)
    for index, residue in enumerate(retained):
        tokens[index] = AA_TO_TOKEN.get(residue, UNK_TOKEN)
        mask[index] = True
    metadata: dict[str, int | bool] = {
        "original_length": len(normalized),
        "retained_length": len(retained),
        "truncated": truncated,
    }
    return tokens, mask, metadata


def batch_pair_features(
    rows: Iterable[dict[str, str]],
    *,
    molecule_config: MolecularFeatureConfig = MolecularFeatureConfig(),
    protein_config: ProteinFeatureConfig = ProteinFeatureConfig(),
) -> dict[str, torch.Tensor]:
    source_features: list[np.ndarray] = []
    destination_features: list[np.ndarray] = []
    protein_features: list[np.ndarray] = []
    protein_tokens: list[np.ndarray] = []
    protein_masks: list[np.ndarray] = []
    for row in rows:
        source_features.append(endpoint_features(row["source_smiles"], molecule_config))
        destination_features.append(endpoint_features(row["destination_smiles"], molecule_config))
        sequence = row["protein_sequence"]
        protein_features.append(
            hashed_kmer_features(
                sequence,
                kmer_sizes=protein_config.kmer_sizes,
                dimension=protein_config.hashed_dimension,
            )
        )
        tokens, mask, _ = tokenize_protein(sequence, max_tokens=protein_config.max_tokens)
        protein_tokens.append(tokens)
        protein_masks.append(mask)
    return {
        "source_features": torch.from_numpy(np.stack(source_features)),
        "destination_features": torch.from_numpy(np.stack(destination_features)),
        "protein_features": torch.from_numpy(np.stack(protein_features)),
        "protein_tokens": torch.from_numpy(np.stack(protein_tokens)),
        "protein_mask": torch.from_numpy(np.stack(protein_masks)),
    }


ATOM_SYMBOLS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B")


def _atom_vector(atom: Chem.Atom) -> list[float]:
    symbol = atom.GetSymbol()
    one_hot = [float(symbol == candidate) for candidate in ATOM_SYMBOLS]
    one_hot.append(float(symbol not in ATOM_SYMBOLS))
    return one_hot + [
        float(atom.GetDegree()) / 4.0,
        float(atom.GetFormalCharge()) / 4.0,
        float(atom.GetTotalNumHs()) / 4.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetAtomicNum() == 0),
    ]


def molecule_to_pyg(smiles: str):
    """按需构建 PyG Data；没有 torch-geometric 时给出明确的可恢复错误。"""
    try:
        from torch_geometric.data import Data
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("M3 需要已安装的 torch-geometric") from exc
    molecule = _require_molecule(smiles)
    node_features = torch.tensor([_atom_vector(atom) for atom in molecule.GetAtoms()])
    edge_indices: list[tuple[int, int]] = []
    edge_features: list[list[float]] = []
    bond_types = (
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    )
    for bond in molecule.GetBonds():
        vector = [float(bond.GetBondType() == item) for item in bond_types]
        vector += [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.extend([(left, right), (right, left)])
        edge_features.extend([vector, vector])
    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float32)
    return Data(x=node_features.float(), edge_index=edge_index, edge_attr=edge_attr)


MOLECULE_GRAPH_NODE_DIMENSION = len(ATOM_SYMBOLS) + 1 + 6
