"""M8 分子键拓扑与被替换 fragment 原子 mask 的确定性派生缓存。"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import lmdb
import numpy as np
import torch
from rdkit import Chem
from torch import Tensor

from bioisostere_pipeline.modeling.graphmvp_adapter import (
    ALLOWED_BONDS,
    ALLOWED_BOND_DIRECTIONS,
)


M8_TOPOLOGY_CACHE_SCHEMA_VERSION = "1.0.0"
_HEADER = struct.Struct("<HIH")


@dataclass(frozen=True)
class FragmentTopology:
    atom_count: int
    edge_index: Tensor
    edge_attr: Tensor
    fragment_mask: Tensor


def _reconstruct_with_fragment_atoms(
    context_smiles: str, fragment_smiles: str
) -> tuple[Chem.Mol, list[int]]:
    """重建 parent，并保留来自 variable fragment 的重原子索引。"""
    context = Chem.MolFromSmiles(context_smiles)
    fragment = Chem.MolFromSmiles(fragment_smiles)
    if context is None or fragment is None:
        raise ValueError("无效的 context 或 fragment SMILES")
    for atom in context.GetAtoms():
        atom.SetIntProp("_m8_fragment_origin", 0)
    for atom in fragment.GetAtoms():
        atom.SetIntProp("_m8_fragment_origin", 1)
    editable = Chem.RWMol(Chem.CombineMols(context, fragment))
    by_label: dict[int, list[int]] = {}
    for atom in editable.GetAtoms():
        if atom.GetAtomicNum() == 0:
            by_label.setdefault(atom.GetAtomMapNum(), []).append(atom.GetIdx())
    if not by_label or any(label <= 0 or len(indices) != 2 for label, indices in by_label.items()):
        raise ValueError("每个连接点标签必须恰好出现两次")
    new_bonds: list[tuple[int, int, Chem.BondType]] = []
    dummy_indices: list[int] = []
    for label in sorted(by_label):
        left, right = by_label[label]
        left_atom = editable.GetAtomWithIdx(left)
        right_atom = editable.GetAtomWithIdx(right)
        if left_atom.GetDegree() != 1 or right_atom.GetDegree() != 1:
            raise ValueError("连接点虚原子的度必须为一")
        left_neighbor = left_atom.GetNeighbors()[0].GetIdx()
        right_neighbor = right_atom.GetNeighbors()[0].GetIdx()
        left_bond = editable.GetBondBetweenAtoms(left, left_neighbor)
        right_bond = editable.GetBondBetweenAtoms(right, right_neighbor)
        bond_type = left_bond.GetBondType()
        if right_bond.GetBondType() != bond_type:
            bond_type = Chem.BondType.SINGLE
        new_bonds.append((left_neighbor, right_neighbor, bond_type))
        dummy_indices.extend((left, right))
    for left, right, bond_type in new_bonds:
        if editable.GetBondBetweenAtoms(left, right) is None:
            editable.AddBond(left, right, bond_type)
    for index in sorted(dummy_indices, reverse=True):
        editable.RemoveAtom(index)
    rebuilt = editable.GetMol()
    Chem.SanitizeMol(rebuilt)
    fragment_atoms = [
        atom.GetIdx()
        for atom in rebuilt.GetAtoms()
        if atom.HasProp("_m8_fragment_origin")
        and atom.GetIntProp("_m8_fragment_origin") == 1
        and atom.GetAtomicNum() > 0
    ]
    return rebuilt, fragment_atoms


def topology_cache_key(parent_smiles: str, context_smiles: str, fragment_smiles: str) -> bytes:
    digest = hashlib.sha256()
    for value in (parent_smiles, context_smiles, fragment_smiles):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.digest()


def _full_structure_match(parent: Chem.Mol, rebuilt: Chem.Mol) -> tuple[int, ...]:
    if parent.GetNumAtoms() != rebuilt.GetNumAtoms():
        raise ValueError(
            f"重建原子数与 parent 不一致：{rebuilt.GetNumAtoms()} != {parent.GetNumAtoms()}"
        )
    match = parent.GetSubstructMatch(rebuilt, useChirality=True)
    if not match:
        # 数据构建允许在 canonical isomeric 比较失败时去除立体化学复核，因此映射也保留同样兜底。
        match = parent.GetSubstructMatch(rebuilt, useChirality=False)
    if len(match) != rebuilt.GetNumAtoms() or len(set(match)) != parent.GetNumAtoms():
        raise ValueError("context+fragment 重建物不能一一映射回 parent 原子")
    return tuple(int(index) for index in match)


def derive_fragment_topology(
    parent_smiles: str,
    context_smiles: str,
    fragment_smiles: str,
) -> FragmentTopology:
    """派生与 GraphMVP parent token 原子顺序对齐的边和 fragment mask。"""
    parent = Chem.MolFromSmiles(parent_smiles)
    if parent is None or parent.GetNumAtoms() == 0:
        raise ValueError(f"无法解析 parent SMILES：{parent_smiles!r}")
    rebuilt, rebuilt_fragment_atoms = _reconstruct_with_fragment_atoms(
        context_smiles, fragment_smiles
    )
    mapping = _full_structure_match(parent, rebuilt)
    fragment_atoms = sorted({mapping[index] for index in rebuilt_fragment_atoms})
    if not fragment_atoms:
        raise ValueError("fragment 没有映射到任何 parent 重原子")

    edges: list[tuple[int, int]] = []
    attributes: list[tuple[int, int]] = []
    for bond in parent.GetBonds():
        try:
            bond_type = ALLOWED_BONDS.index(bond.GetBondType())
            bond_direction = ALLOWED_BOND_DIRECTIONS.index(bond.GetBondDir())
        except ValueError as exc:
            raise ValueError(
                f"M8 不支持 parent 键类型/方向：{bond.GetBondType()}/{bond.GetBondDir()}"
            ) from exc
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((left, right), (right, left)))
        attributes.extend(((bond_type, bond_direction), (bond_type, bond_direction)))

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(attributes, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.long)
    fragment_mask = torch.zeros(parent.GetNumAtoms(), dtype=torch.bool)
    fragment_mask[fragment_atoms] = True
    return FragmentTopology(parent.GetNumAtoms(), edge_index, edge_attr, fragment_mask)


def pack_fragment_topology(topology: FragmentTopology) -> bytes:
    atom_count = int(topology.atom_count)
    edge_index = topology.edge_index.detach().cpu().numpy().astype("<u2", copy=False)
    edge_attr = topology.edge_attr.detach().cpu().numpy().astype("u1", copy=False)
    fragment_indices = (
        topology.fragment_mask.nonzero(as_tuple=False)
        .flatten()
        .cpu()
        .numpy()
        .astype("<u2", copy=False)
    )
    if not 0 < atom_count < 65536:
        raise ValueError(f"atom_count 超出 uint16：{atom_count}")
    if edge_index.shape[0] != 2 or edge_attr.shape != (edge_index.shape[1], 2):
        raise ValueError("edge_index/edge_attr 形状不一致")
    if topology.fragment_mask.shape != (atom_count,) or len(fragment_indices) == 0:
        raise ValueError("fragment_mask 形状非法或为空")
    if edge_index.size and int(edge_index.max()) >= atom_count:
        raise ValueError("edge_index 超过 atom_count")
    return b"".join(
        (
            _HEADER.pack(atom_count, edge_index.shape[1], len(fragment_indices)),
            edge_index.tobytes(order="C"),
            edge_attr.tobytes(order="C"),
            fragment_indices.tobytes(order="C"),
        )
    )


def unpack_fragment_topology(payload: bytes) -> FragmentTopology:
    if len(payload) < _HEADER.size:
        raise ValueError("M8 topology cache payload 截断")
    atom_count, edge_count, fragment_count = _HEADER.unpack_from(payload)
    expected = _HEADER.size + edge_count * 2 * 2 + edge_count * 2 + fragment_count * 2
    if atom_count == 0 or fragment_count == 0 or len(payload) != expected:
        raise ValueError(f"M8 topology cache payload 长度非法：{len(payload)} != {expected}")
    offset = _HEADER.size
    edge_bytes = edge_count * 2 * 2
    edge_index = np.frombuffer(payload, dtype="<u2", count=edge_count * 2, offset=offset).reshape(2, edge_count).copy()
    offset += edge_bytes
    edge_attr = np.frombuffer(payload, dtype="u1", count=edge_count * 2, offset=offset).reshape(edge_count, 2).copy()
    offset += edge_count * 2
    fragment_indices = np.frombuffer(payload, dtype="<u2", count=fragment_count, offset=offset).copy()
    if edge_index.size and int(edge_index.max()) >= atom_count:
        raise ValueError("缓存 edge_index 超过 atom_count")
    if int(fragment_indices.max()) >= atom_count or len(np.unique(fragment_indices)) != fragment_count:
        raise ValueError("缓存 fragment indices 非法")
    fragment_mask = torch.zeros(atom_count, dtype=torch.bool)
    fragment_mask[torch.from_numpy(fragment_indices.astype(np.int64))] = True
    return FragmentTopology(
        atom_count=atom_count,
        edge_index=torch.from_numpy(edge_index.astype(np.int64)),
        edge_attr=torch.from_numpy(edge_attr.astype(np.int64)),
        fragment_mask=fragment_mask,
    )


class M8TopologyCache:
    def __init__(self, path: str | Path, *, readonly: bool = True, map_size: int = 16 * 1024**3):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.environment = lmdb.open(
            str(self.path),
            readonly=readonly,
            lock=not readonly,
            readahead=False,
            meminit=False,
            subdir=True,
            map_size=map_size,
            max_readers=1024,
        )
        self.readonly = readonly

    def get(self, parent_smiles: str, context_smiles: str, fragment_smiles: str) -> FragmentTopology:
        key = topology_cache_key(parent_smiles, context_smiles, fragment_smiles)
        with self.environment.begin(write=False) as transaction:
            payload = transaction.get(key)
        if payload is None:
            raise KeyError("M8 topology cache 缺少 parent/context/fragment 组合")
        return unpack_fragment_topology(payload)

    def put_many(self, records: list[tuple[str, str, str, FragmentTopology]]) -> None:
        if self.readonly:
            raise RuntimeError("只读 M8 topology cache 不能写入")
        with self.environment.begin(write=True) as transaction:
            for parent, context, fragment, topology in records:
                key = topology_cache_key(parent, context, fragment)
                payload = pack_fragment_topology(topology)
                if not transaction.put(key, payload, overwrite=False):
                    previous = transaction.get(key)
                    if previous != payload:
                        raise RuntimeError("M8 topology cache 哈希碰撞或派生结果不一致")

    def count(self) -> int:
        with self.environment.begin(write=False) as transaction:
            return int(transaction.stat()["entries"])

    def close(self) -> None:
        self.environment.close()

    def __enter__(self) -> "M8TopologyCache":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
