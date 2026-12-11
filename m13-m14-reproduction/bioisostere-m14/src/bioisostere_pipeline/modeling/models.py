from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from .features import AA_TO_TOKEN, MOLECULE_GRAPH_NODE_DIMENSION


CLASS_ORDER = ("decreased", "conserved", "increased")


@dataclass
class MultitaskOutput:
    regression: Tensor
    logits: Tensor
    regression_shared: Tensor | None = None
    regression_endpoint_residual: Tensor | None = None
    log_variance: Tensor | None = None
    aux_loss: Tensor | None = None

    @property
    def probabilities(self) -> Tensor:
        return self.logits.softmax(dim=-1)


def swap_directional_logits(logits: Tensor, permutation: tuple[int, ...] | None = None) -> Tensor:
    if permutation is None:
        if logits.shape[-1] == 3:
            permutation = (2, 1, 0)
        elif logits.shape[-1] == 4:
            permutation = (3, 2, 1, 0)
        elif logits.shape[-1] == 5:
            permutation = (4, 3, 2, 1, 0)
        else:
            raise ValueError("非 3/4/5 分类 logits 必须显式提供方向交换 permutation")
    if sorted(permutation) != list(range(logits.shape[-1])):
        raise ValueError("分类方向交换 permutation 非法")
    return logits.index_select(-1, torch.tensor(permutation, device=logits.device))


class DirectionalAntisymmetricHead(nn.Module):
    """把任意有序表示头变成精确满足方向约束的多任务头。"""

    def __init__(
        self,
        representation_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        linear: bool = False,
        class_count: int = 3,
        class_swap_permutation: tuple[int, ...] | None = None,
    ):
        super().__init__()
        if linear:
            self.trunk = nn.Identity()
            output_dim = representation_dim
        else:
            self.trunk = nn.Sequential(
                nn.Linear(representation_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            output_dim = hidden_dim
        self.regression_head = nn.Linear(output_dim, 1)
        self.classification_head = nn.Linear(output_dim, class_count)
        self.class_swap_permutation = class_swap_permutation

    def _raw(self, ordered_representation: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.trunk(ordered_representation)
        return self.regression_head(hidden).squeeze(-1), self.classification_head(hidden)

    def forward(
        self,
        representation_ab: Tensor,
        representation_ba: Tensor,
        endpoint_index: Tensor | None = None,
    ) -> MultitaskOutput:
        del endpoint_index
        regression_ab, logits_ab = self._raw(representation_ab)
        regression_ba, logits_ba = self._raw(representation_ba)
        regression = 0.5 * (regression_ab - regression_ba)
        logits = 0.5 * (
            logits_ab + swap_directional_logits(logits_ba, self.class_swap_permutation)
        )
        return MultitaskOutput(regression=regression, logits=logits)


class B2FingerprintKmerBaseline(nn.Module):
    """Morgan/描述符端点 + hashed k-mer 的正则线性/浅层 MLP 基线。"""

    def __init__(
        self,
        molecule_dim: int,
        protein_dim: int,
        hidden_dim: int = 128,
        interaction_dim: int = 64,
        dropout: float = 0.1,
        linear: bool = False,
    ):
        super().__init__()
        self.molecule_projection = nn.Linear(molecule_dim, interaction_dim)
        self.protein_projection = nn.Linear(protein_dim, interaction_dim)
        ordered_dim = molecule_dim * 4 + interaction_dim
        self.head = DirectionalAntisymmetricHead(
            ordered_dim,
            ordered_dim if linear else hidden_dim,
            dropout=0.0 if linear else dropout,
            linear=linear,
        )

    def _ordered(self, source: Tensor, destination: Tensor, protein: Tensor) -> Tensor:
        difference = destination - source
        interaction = self.molecule_projection(difference) * self.protein_projection(protein)
        return torch.cat([source, destination, difference, difference.abs(), interaction], dim=-1)

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source = batch["source_features"]
        destination = batch["destination_features"]
        protein = batch["protein_features"]
        return self.head(
            self._ordered(source, destination, protein),
            self._ordered(destination, source, protein),
        )


class DualTowerMLP(nn.Module):
    def __init__(
        self,
        molecule_dim: int,
        protein_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.molecule_encoder = nn.Sequential(
            nn.Linear(molecule_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.protein_encoder = nn.Sequential(
            nn.Linear(protein_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = DirectionalAntisymmetricHead(hidden_dim * 5, hidden_dim, dropout)

    @staticmethod
    def _ordered(source: Tensor, destination: Tensor, protein: Tensor) -> Tensor:
        difference = destination - source
        return torch.cat(
            [source, destination, difference, difference.abs(), difference * protein], dim=-1
        )

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source = self.molecule_encoder(batch["source_features"])
        destination = self.molecule_encoder(batch["destination_features"])
        protein = self.protein_encoder(batch["protein_features"])
        return self.head(
            self._ordered(source, destination, protein),
            self._ordered(destination, source, protein),
        )


class ProteinCNN(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        embedding_dim: int = 64,
        kernels: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(len(AA_TO_TOKEN) + 2, embedding_dim, padding_idx=0)
        channels = max(1, hidden_dim // len(kernels))
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(embedding_dim, channels, kernel, padding=kernel // 2)
                for kernel in kernels
            ]
        )
        self.output = nn.Sequential(
            nn.Linear(channels * len(kernels), hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, tokens: Tensor, mask: Tensor | None = None) -> Tensor:
        embedded = self.embedding(tokens).transpose(1, 2)
        if mask is None:
            mask = tokens.ne(0)
        mask_3d = mask.unsqueeze(1)
        pooled: list[Tensor] = []
        for convolution in self.convolutions:
            activations = torch.nn.functional.gelu(convolution(embedded))
            activations = activations.masked_fill(~mask_3d, torch.finfo(activations.dtype).min)
            maximum = activations.amax(dim=-1)
            maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
            pooled.append(maximum)
        return self.output(torch.cat(pooled, dim=-1))


class SharedMoleculeProteinCNN(nn.Module):
    def __init__(
        self,
        molecule_dim: int,
        hidden_dim: int = 256,
        protein_embedding_dim: int = 64,
        protein_kernels: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.molecule_encoder = nn.Sequential(
            nn.Linear(molecule_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.protein_encoder = ProteinCNN(
            hidden_dim, protein_embedding_dim, protein_kernels, dropout
        )
        self.head = DirectionalAntisymmetricHead(hidden_dim * 5, hidden_dim, dropout)

    @staticmethod
    def _ordered(source: Tensor, destination: Tensor, protein: Tensor) -> Tensor:
        difference = destination - source
        return torch.cat(
            [source, destination, difference, difference.abs(), difference * protein], dim=-1
        )

    def _encode_protein(self, batch: Mapping[str, Tensor]) -> Tensor:
        """同一 batch 的重复序列只编码一次，再按原始行次序展开。

        全量 MMP 表会让同一靶蛋白在数百万行中重复出现。缓存提供稳定的
        ``protein_index``，因此可以在不改变模型输入合同的前提下消除 batch
        内重复 CNN 计算。没有审计索引的 fixture/原始特征路径继续逐行编码。
        """
        tokens = batch["protein_tokens"]
        mask = batch.get("protein_mask")
        protein_index = batch.get("protein_index")
        if protein_index is None or protein_index.numel() <= 1:
            return self.protein_encoder(tokens, mask)

        unique_indices, inverse = torch.unique(
            protein_index, sorted=False, return_inverse=True
        )
        unique_count = unique_indices.numel()
        if unique_count == protein_index.numel():
            return self.protein_encoder(tokens, mask)

        positions = torch.arange(protein_index.numel(), device=protein_index.device)
        first_positions = torch.full(
            (unique_count,), protein_index.numel(), dtype=torch.long, device=protein_index.device
        )
        first_positions.scatter_reduce_(
            0, inverse, positions, reduce="amin", include_self=True
        )
        unique_mask = None if mask is None else mask.index_select(0, first_positions)
        unique_embeddings = self.protein_encoder(
            tokens.index_select(0, first_positions), unique_mask
        )
        return unique_embeddings.index_select(0, inverse)

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source = self.molecule_encoder(batch["source_features"])
        destination = self.molecule_encoder(batch["destination_features"])
        protein = self._encode_protein(batch)
        return self.head(
            self._ordered(source, destination, protein),
            self._ordered(destination, source, protein),
        )


class LocalEditProteinFusion(nn.Module):
    """局部编辑感知的蛋白—分子对融合模型。

    端点分子、被替换片段和局部 context 分开编码；冻结的预训练蛋白
    表征通过门控低秩双线性交互调制编辑表示。最终仍由结构性反对称头
    保证 A→B 与 B→A 的回归/分类方向严格一致。
    """

    def __init__(
        self,
        molecule_dim: int,
        edit_dim: int,
        pretrained_protein_dim: int,
        hidden_dim: int = 384,
        dropout: float = 0.15,
    ):
        super().__init__()

        def encoder(input_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

        self.molecule_encoder = encoder(molecule_dim)
        self.fragment_encoder = encoder(edit_dim)
        self.context_encoder = encoder(edit_dim)
        self.protein_encoder = encoder(pretrained_protein_dim)
        self.scalar_encoder = encoder(2)
        self.protein_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid())
        # source/destination molecule, source/destination fragment, molecule/edit
        # differences, context, protein, scalar and three protein interactions.
        ordered_dim = hidden_dim * 13
        self.head = DirectionalAntisymmetricHead(ordered_dim, hidden_dim * 2, dropout)

    def _ordered(
        self,
        source: Tensor,
        destination: Tensor,
        source_fragment: Tensor,
        destination_fragment: Tensor,
        context: Tensor,
        protein: Tensor,
        scalar: Tensor,
    ) -> Tensor:
        molecule_delta = destination - source
        edit_delta = destination_fragment - source_fragment
        gate = self.protein_gate(protein)
        return torch.cat(
            [
                source,
                destination,
                source_fragment,
                destination_fragment,
                molecule_delta,
                molecule_delta.abs(),
                edit_delta,
                edit_delta.abs(),
                context,
                protein,
                scalar,
                molecule_delta * gate,
                edit_delta * gate,
            ],
            dim=-1,
        )

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source = self.molecule_encoder(batch["source_features"])
        destination = self.molecule_encoder(batch["destination_features"])
        source_fragment = self.fragment_encoder(batch["source_fragment_features"])
        destination_fragment = self.fragment_encoder(batch["destination_fragment_features"])
        context = self.context_encoder(batch["context_features"])
        protein = self.protein_encoder(batch["protein_pretrained_features"])
        scalar = self.scalar_encoder(batch["edit_scalar_features"])
        return self.head(
            self._ordered(
                source,
                destination,
                source_fragment,
                destination_fragment,
                context,
                protein,
                scalar,
            ),
            self._ordered(
                destination,
                source,
                destination_fragment,
                source_fragment,
                context,
                protein,
                scalar,
            ),
        )


try:  # optional M3 dependency
    from torch_geometric.nn import GINEConv, global_mean_pool

    PYG_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on optional environment
    GINEConv = None
    global_mean_pool = None
    PYG_AVAILABLE = False


class MolecularGNNEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        if not PYG_AVAILABLE:
            raise RuntimeError("M3 需要 torch-geometric")
        self.input = nn.Linear(MOLECULE_GRAPH_NODE_DIMENSION, hidden_dim)
        self.edge = nn.Linear(6, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GINEConv(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
                    ),
                    edge_dim=hidden_dim,
                )
                for _ in range(layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph) -> Tensor:
        hidden = self.input(graph.x)
        edge_attr = self.edge(graph.edge_attr)
        for layer, norm in zip(self.layers, self.norms):
            update = layer(hidden, graph.edge_index, edge_attr)
            hidden = norm(hidden + self.dropout(torch.nn.functional.gelu(update)))
        return global_mean_pool(hidden, graph.batch)


class MolecularGNNProteinCNN(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        gnn_layers: int = 3,
        protein_embedding_dim: int = 64,
        protein_kernels: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.molecule_encoder = MolecularGNNEncoder(hidden_dim, gnn_layers, dropout)
        self.protein_encoder = ProteinCNN(
            hidden_dim, protein_embedding_dim, protein_kernels, dropout
        )
        self.head = DirectionalAntisymmetricHead(hidden_dim * 5, hidden_dim, dropout)

    @staticmethod
    def _ordered(source: Tensor, destination: Tensor, protein: Tensor) -> Tensor:
        difference = destination - source
        return torch.cat(
            [source, destination, difference, difference.abs(), difference * protein], dim=-1
        )

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source = self.molecule_encoder(batch["source_graph"])
        destination = self.molecule_encoder(batch["destination_graph"])
        protein = self.protein_encoder(batch["protein_tokens"], batch.get("protein_mask"))
        return self.head(
            self._ordered(source, destination, protein),
            self._ordered(destination, source, protein),
        )


def build_model(
    architecture: str,
    *,
    molecule_dim: int,
    protein_dim: int = 8192,
    hidden_dim: int = 256,
    dropout: float = 0.2,
    gnn_layers: int = 3,
    protein_kernels: tuple[int, ...] = (3, 5, 7),
    edit_dim: int = 512,
    pretrained_protein_dim: int = 961,
) -> nn.Module:
    if architecture == "b2_fingerprint_protein_kmer":
        return B2FingerprintKmerBaseline(
            molecule_dim, protein_dim, hidden_dim, dropout=dropout, linear=True
        )
    if architecture == "m1_dual_tower_mlp":
        return DualTowerMLP(molecule_dim, protein_dim, hidden_dim, dropout)
    if architecture == "m2_shared_molecule_protein_cnn":
        return SharedMoleculeProteinCNN(
            molecule_dim,
            hidden_dim,
            protein_kernels=protein_kernels,
            dropout=dropout,
        )
    if architecture == "m3_molecular_gnn_protein_cnn":
        return MolecularGNNProteinCNN(
            hidden_dim,
            gnn_layers,
            protein_kernels=protein_kernels,
            dropout=dropout,
        )
    if architecture == "m6_local_edit_pretrained_protein_fusion":
        return LocalEditProteinFusion(
            molecule_dim,
            edit_dim,
            pretrained_protein_dim,
            hidden_dim,
            dropout,
        )
    raise ValueError(f"未知模型架构：{architecture}")
