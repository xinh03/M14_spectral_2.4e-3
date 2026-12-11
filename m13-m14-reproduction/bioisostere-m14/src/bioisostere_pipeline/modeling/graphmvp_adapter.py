"""GraphMVP 2D GIN 的现代 PyG 适配器。

模型结构和特征字典来自 GraphMVP（MIT，commit
80c42aff21ece462c951cfda110f8eaf866aea0c），此处只保留下游 2D 节点编码所需最小实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from rdkit import Chem
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


GRAPHMVP_COMMIT = "80c42aff21ece462c951cfda110f8eaf866aea0c"
GRAPHMVP_CHECKPOINT_SHA256 = "067c89d9b7a1eef199e2071c63fc73b437357048956d692fe6da7ef05d4ebee2"

ATOM_TYPES = 120
CHIRALITY_TYPES = 3
BOND_TYPES = 6
BOND_DIRECTIONS = 3
ALLOWED_CHIRALITY = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
)
ALLOWED_BONDS = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
ALLOWED_BOND_DIRECTIONS = (
    Chem.rdchem.BondDir.NONE,
    Chem.rdchem.BondDir.ENDUPRIGHT,
    Chem.rdchem.BondDir.ENDDOWNRIGHT,
)


class GraphMVPGINConv(MessagePassing):
    def __init__(self, embedding_dim: int):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2), nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )
        self.edge_embedding1 = nn.Embedding(BOND_TYPES, embedding_dim)
        self.edge_embedding2 = nn.Embedding(BOND_DIRECTIONS, embedding_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight)
        nn.init.xavier_uniform_(self.edge_embedding2.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.shape[0])
        self_loop_attr = torch.zeros((x.shape[0], 2), dtype=edge_attr.dtype, device=edge_attr.device)
        self_loop_attr[:, 0] = 4
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: Tensor) -> Tensor:
        return self.mlp(aggr_out)


class GraphMVPGIN(nn.Module):
    def __init__(self, layers: int = 5, embedding_dim: int = 300, drop_ratio: float = 0.0):
        super().__init__()
        if layers < 2:
            raise ValueError("GraphMVP 至少需要 2 层")
        self.num_layer = layers
        self.drop_ratio = drop_ratio
        self.JK = "last"
        # 名称必须与官方 checkpoint 完全相同。
        self.x_embedding1 = nn.Embedding(ATOM_TYPES, embedding_dim)
        self.x_embedding2 = nn.Embedding(CHIRALITY_TYPES, embedding_dim)
        nn.init.xavier_uniform_(self.x_embedding1.weight)
        nn.init.xavier_uniform_(self.x_embedding2.weight)
        self.gnns = nn.ModuleList([GraphMVPGINConv(embedding_dim) for _ in range(layers)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(embedding_dim) for _ in range(layers)])

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        hidden = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        for layer, (convolution, normalization) in enumerate(zip(self.gnns, self.batch_norms)):
            update = normalization(convolution(hidden, edge_index, edge_attr))
            if layer != self.num_layer - 1:
                update = F.relu(update)
            hidden = F.dropout(update, self.drop_ratio, training=self.training)
        return hidden


def smiles_to_graphmvp(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"GraphMVP 无法解析 SMILES：{smiles!r}")
    atoms = []
    for atom in molecule.GetAtoms():
        atomic_number = atom.GetAtomicNum()
        if not 1 <= atomic_number <= 118:
            raise ValueError(f"GraphMVP 不支持原子序数：{atomic_number}")
        try:
            chirality = ALLOWED_CHIRALITY.index(atom.GetChiralTag())
        except ValueError as exc:
            raise ValueError(f"GraphMVP 不支持手性类型：{atom.GetChiralTag()}") from exc
        atoms.append([atomic_number - 1, chirality])
    edges, edge_features = [], []
    for bond in molecule.GetBonds():
        try:
            bond_type = ALLOWED_BONDS.index(bond.GetBondType())
            bond_direction = ALLOWED_BOND_DIRECTIONS.index(bond.GetBondDir())
        except ValueError as exc:
            raise ValueError(f"GraphMVP 不支持键类型/方向：{bond.GetBondType()}/{bond.GetBondDir()}") from exc
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(left, right), (right, left)])
        edge_features.extend([[bond_type, bond_direction], [bond_type, bond_direction]])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.long)
    return Data(x=torch.tensor(atoms, dtype=torch.long), edge_index=edge_index, edge_attr=edge_attr)


@dataclass(frozen=True)
class GraphMVPTokenBatch:
    tokens: Tensor
    token_mask: Tensor
    graph_embedding: Tensor
    atom_counts: Tensor


class GraphMVPEncoder(nn.Module):
    def __init__(self, checkpoint_path: str | Path, *, freeze: bool = True):
        super().__init__()
        self.backbone = GraphMVPGIN()
        state = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        if not isinstance(state, dict):
            raise ValueError("GraphMVP checkpoint 顶层必须是 state_dict")
        self.backbone.load_state_dict(state, strict=True)
        self.loaded_parameter_elements = sum(value.numel() for value in state.values())
        self.expected_parameter_elements = sum(value.numel() for value in self.backbone.state_dict().values())
        if self.loaded_parameter_elements != self.expected_parameter_elements:
            raise ValueError("GraphMVP checkpoint 元素覆盖率不是 100%")
        if freeze:
            self.backbone.requires_grad_(False)

    @property
    def checkpoint_coverage(self) -> float:
        return self.loaded_parameter_elements / self.expected_parameter_elements

    def forward(self, graphs: Batch) -> GraphMVPTokenBatch:
        flat = self.backbone(graphs.x, graphs.edge_index, graphs.edge_attr)
        counts = graphs.ptr[1:] - graphs.ptr[:-1]
        maximum = int(counts.max().item())
        tokens = flat.new_zeros((graphs.num_graphs, maximum, flat.shape[-1]))
        mask = torch.zeros((graphs.num_graphs, maximum), dtype=torch.bool, device=flat.device)
        pooled = []
        for index, (start, end) in enumerate(zip(graphs.ptr[:-1], graphs.ptr[1:])):
            start_i, end_i = int(start.item()), int(end.item())
            length = end_i - start_i
            tokens[index, :length] = flat[start_i:end_i]
            mask[index, :length] = True
            pooled.append(flat[start_i:end_i].mean(dim=0))
        return GraphMVPTokenBatch(tokens, mask, torch.stack(pooled), counts)

    def encode_smiles(self, smiles: Iterable[str], device: torch.device | str) -> GraphMVPTokenBatch:
        batch = Batch.from_data_list([smiles_to_graphmvp(value) for value in smiles]).to(device)
        return self(batch)
