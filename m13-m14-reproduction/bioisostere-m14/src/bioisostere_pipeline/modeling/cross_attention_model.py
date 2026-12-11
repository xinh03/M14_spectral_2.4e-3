"""M7 预训练分子图 token—蛋白 token 交叉注意力模型。"""

from __future__ import annotations

import copy
import math
from typing import Mapping

import torch
from torch import Tensor, nn

from .models import DirectionalAntisymmetricHead, MultitaskOutput


def _require_nonempty_mask(mask: Tensor, name: str) -> None:
    if mask.ndim != 2 or not torch.all(mask.any(dim=1)):
        raise ValueError(f"{name} 的每个样本必须至少有一个有效 token")


def sinusoidal_positions(length: int, dimension: int, *, device, dtype) -> Tensor:
    if dimension % 2:
        raise ValueError("位置编码维度必须为偶数")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(
        torch.arange(0, dimension, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / dimension)
    )
    result = torch.zeros((length, dimension), device=device, dtype=torch.float32)
    result[:, 0::2] = torch.sin(position * scale)
    result[:, 1::2] = torch.cos(position * scale)
    return result.to(dtype=dtype)


class PreLNCrossAttentionBlock(nn.Module):
    def __init__(self, dimension: int = 384, heads: int = 8, dropout: float = 0.1, ffn_dim: int = 1536):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension 必须能被 heads 整除")
        self.query_norm = nn.LayerNorm(dimension)
        self.context_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dimension)
        self.ffn = nn.Sequential(
            nn.Linear(dimension, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, dimension), nn.Dropout(dropout),
        )

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        context_mask: Tensor,
        query_mask: Tensor | None = None,
    ) -> Tensor:
        # ``query_mask`` is accepted for parity with the OT blocks; softmax
        # attention only needs the key-padding mask.
        del query_mask
        update, _ = self.attention(
            self.query_norm(query), self.context_norm(context), self.context_norm(context),
            key_padding_mask=~context_mask, need_weights=False,
        )
        hidden = query + self.attention_dropout(update)
        return hidden + self.ffn(self.ffn_norm(hidden))


def make_cross_block(
    dimension: int = 384,
    heads: int = 8,
    dropout: float = 0.1,
    ffn_dim: int = 1536,
    *,
    interaction_module: str = "attention",
    **ot_options,
):
    """Build the baseline or an OT interaction block.

    The shared OT package is imported lazily so that baseline M14 runs never
    depend on the repository-root ``src`` tree.
    """
    module = str(interaction_module or "attention").lower()
    if module in {"attention", "softmax", "baseline"}:
        return PreLNCrossAttentionBlock(dimension, heads, dropout, ffn_dim)
    from .ot_cross_attention import make_ot_cross_block

    return make_ot_cross_block(
        PreLNCrossAttentionBlock,
        dimension,
        heads,
        dropout,
        ffn_dim,
        interaction_module=module,
        **ot_options,
    )


class ProteinPerceiver(nn.Module):
    def __init__(self, input_dim: int = 480, dimension: int = 384, latent_count: int = 32, layers: int = 2):
        super().__init__()
        self.projection = nn.Linear(input_dim, dimension)
        self.latents = nn.Parameter(torch.empty(latent_count, dimension))
        nn.init.normal_(self.latents, std=0.02)
        self.blocks = nn.ModuleList([PreLNCrossAttentionBlock(dimension) for _ in range(layers)])

    def forward(self, residues: Tensor, mask: Tensor) -> Tensor:
        _require_nonempty_mask(mask, "protein_mask")
        hidden = self.projection(residues)
        hidden = hidden + sinusoidal_positions(hidden.shape[1], hidden.shape[2], device=hidden.device, dtype=hidden.dtype)
        latents = self.latents.unsqueeze(0).expand(hidden.shape[0], -1, -1)
        for block in self.blocks:
            latents = block(latents, hidden, mask)
        return latents


class MaskedAttentionPool(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.score = nn.Linear(dimension, 1)

    def forward(self, tokens: Tensor, mask: Tensor) -> Tensor:
        _require_nonempty_mask(mask, "molecule_mask")
        scores = self.score(tokens).squeeze(-1)
        # autocast 时 Linear 输出可能是 bf16，而残差 token 仍为 fp32；填充值
        # 必须跟随实际 score dtype，否则 fp32 最小值写入 bf16 会溢出。
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1).masked_fill(~mask, 0.0)
        return torch.sum(tokens * weights.unsqueeze(-1), dim=1)


class M7CrossAttentionDelta(nn.Module):
    """接受已由受审编码器产生的 token；source/destination 不拥有独立塔。"""

    def __init__(
        self, molecule_dim: int = 768, protein_dim: int = 480, knowledge_dim: int = 1536,
        local_edit_dim: int = 0, dimension: int = 384, endpoint_count: int = 2,
        endpoint_dim: int = 16, cross_layers: int = 2, heads: int = 8, dropout: float = 0.1,
        protein_latent_count: int = 32, protein_layers: int = 2, class_count: int = 3,
        hybrid_protein: bool = False,
    ):
        super().__init__()
        self.molecule_projection = nn.Linear(molecule_dim, dimension)
        self.local_edit_projection = nn.Linear(local_edit_dim, dimension) if local_edit_dim else None
        self.knowledge_projection = nn.Sequential(nn.Linear(knowledge_dim, dimension), nn.GELU())
        self.protein_encoder = ProteinPerceiver(
            protein_dim, dimension, latent_count=protein_latent_count, layers=protein_layers
        )
        self.residue_protein_encoder = copy.deepcopy(self.protein_encoder) if hybrid_protein else None
        self.residue_gate_logit = nn.Parameter(torch.full((dimension,), -4.0)) if hybrid_protein else None
        self.cross_blocks = nn.ModuleList([
            PreLNCrossAttentionBlock(dimension, heads, dropout, dimension * 4)
            for _ in range(cross_layers)
        ])
        self.pool = MaskedAttentionPool(dimension)
        self.knowledge_gate = nn.Sequential(nn.Linear(dimension * 2, dimension), nn.Sigmoid())
        self.endpoint_embedding = nn.Embedding(endpoint_count, endpoint_dim)
        class_swap = (3, 2, 1, 0) if class_count == 4 else None
        self.head = DirectionalAntisymmetricHead(
            dimension * 5 + endpoint_dim, dimension, dropout,
            class_count=class_count, class_swap_permutation=class_swap,
        )

    def _condition(
        self, molecule_tokens: Tensor, molecule_mask: Tensor, protein_latents: Tensor,
        knowledge: Tensor, local_tokens: Tensor | None = None, local_mask: Tensor | None = None,
    ) -> Tensor:
        _require_nonempty_mask(molecule_mask, "molecule_mask")
        hidden = self.molecule_projection(molecule_tokens)
        mask = molecule_mask
        if local_tokens is not None:
            if self.local_edit_projection is None or local_mask is None:
                raise ValueError("提供 local_tokens 时必须配置 local_edit_dim 和 local_mask")
            _require_nonempty_mask(local_mask, "local_mask")
            hidden = torch.cat([hidden, self.local_edit_projection(local_tokens)], dim=1)
            mask = torch.cat([mask, local_mask], dim=1)
        protein_mask = torch.ones(protein_latents.shape[:2], dtype=torch.bool, device=protein_latents.device)
        for block in self.cross_blocks:
            hidden = block(hidden, protein_latents, protein_mask)
        pooled = self.pool(hidden, mask)
        knowledge_hidden = self.knowledge_projection(knowledge)
        gate = self.knowledge_gate(torch.cat([pooled, knowledge_hidden], dim=-1))
        return pooled + gate * knowledge_hidden

    @staticmethod
    def _ordered(source: Tensor, destination: Tensor, endpoint: Tensor) -> Tensor:
        difference = destination - source
        return torch.cat([
            source, destination, difference, difference.abs(), source * destination, endpoint
        ], dim=-1)

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        if self.residue_protein_encoder is not None:
            if "protein_summary_tokens" not in batch or "protein_summary_mask" not in batch:
                raise ValueError("hybrid protein 模式缺少 summary tokens/mask")
            summary_latents = self.protein_encoder(
                batch["protein_summary_tokens"], batch["protein_summary_mask"]
            )
            residue_latents = self.residue_protein_encoder(
                batch["protein_tokens"], batch["protein_mask"]
            )
            protein_latents = summary_latents + torch.sigmoid(self.residue_gate_logit) * residue_latents
        else:
            protein_latents = self.protein_encoder(batch["protein_tokens"], batch["protein_mask"])
        source = self._condition(
            batch["source_tokens"], batch["source_mask"], protein_latents, batch["source_knowledge"],
            batch.get("source_local_tokens"), batch.get("source_local_mask"),
        )
        destination = self._condition(
            batch["destination_tokens"], batch["destination_mask"], protein_latents,
            batch["destination_knowledge"], batch.get("destination_local_tokens"),
            batch.get("destination_local_mask"),
        )
        endpoint = self.endpoint_embedding(batch["endpoint"].long())
        return self.head(
            self._ordered(source, destination, endpoint),
            self._ordered(destination, source, endpoint),
        )


class M7GraphMVPCrossAttentionDelta(M7CrossAttentionDelta):
    """GraphMVP 300 维节点 token + ESM-2 480 维蛋白 token 的 M7 实例。"""

    def __init__(self, **kwargs):
        forbidden = {"molecule_dim", "protein_dim", "knowledge_dim"} & set(kwargs)
        if forbidden:
            raise ValueError(f"固定维度不能覆盖：{sorted(forbidden)}")
        super().__init__(molecule_dim=300, protein_dim=480, knowledge_dim=300, **kwargs)
