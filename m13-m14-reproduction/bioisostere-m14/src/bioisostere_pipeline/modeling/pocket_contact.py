"""Contact-aware P2Rank pocket encoder.

The encoder turns pocket residue tokens (ESM-2 hidden states) plus a C-alpha
distance-bin matrix into pocket latents.  The contact bins are used as a learned
attention bias, so residues that are close in 3D can exchange information even
when they are far apart in sequence.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ContactBiasedSelfAttention(nn.Module):
    """Pre-LN self-attention with a learned bias per 3D contact bin."""

    def __init__(
        self,
        dimension: int = 384,
        heads: int = 8,
        dropout: float = 0.1,
        ffn_dim: int | None = None,
        contact_bins: int = 6,
    ) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension 必须能被 heads 整除")
        self.dimension = dimension
        self.heads = heads
        self.query_norm = nn.LayerNorm(dimension)
        self.key_norm = nn.LayerNorm(dimension)
        self.value_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dimension)
        self.ffn = nn.Sequential(
            nn.Linear(dimension, ffn_dim or dimension * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim or dimension * 4, dimension),
            nn.Dropout(dropout),
        )
        self.contact_bias = nn.Embedding(contact_bins, heads)
        nn.init.zeros_(self.contact_bias.weight)

    def forward(self, hidden: Tensor, mask: Tensor, contact: Tensor) -> Tensor:
        # hidden [B, P, D], mask [B, P], contact [B, P, P] integer bins.
        if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
            raise ValueError("hidden/mask 形状不一致")
        if contact.shape != mask.shape + (mask.shape[1],):
            raise ValueError("contact 形状必须为 [B, P, P]")
        batch, length, _ = hidden.shape
        bias = self.contact_bias(contact.long())  # [B, P, P, H]
        bias = bias.permute(0, 3, 1, 2)  # [B, H, P, P]
        key_padding = (~mask)[:, None, None, :].expand(-1, self.heads, -1, -1)
        bias = bias.masked_fill(
            key_padding, torch.finfo(bias.dtype).min
        ).reshape(batch * self.heads, length, length)
        update, _ = self.attention(
            self.query_norm(hidden),
            self.key_norm(hidden),
            self.value_norm(hidden),
            attn_mask=bias,
            need_weights=False,
        )
        hidden = hidden + self.attention_dropout(update)
        hidden = hidden + self.ffn(self.ffn_norm(hidden))
        return hidden.masked_fill(~mask.unsqueeze(-1), 0.0)


class PocketGraphEncoder(nn.Module):
    """Dense GCN over the 8 A pocket contact graph (UniDTI-style).

    The contact bins are converted to a binary adjacency (<8 A), padded nodes
    are removed from the graph, and two dense message-passing layers are applied.
    With P <= 64 this is cheaper than a sparse graph library and keeps the
    pocket residue order aligned with the contact-biased attention stream.
    """

    def __init__(
        self,
        input_dim: int = 480,
        dimension: int = 384,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, dimension)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dimension),
                    nn.Linear(dimension, dimension),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(layers)
            ]
        )
        self.output_norm = nn.LayerNorm(dimension)

    def forward(self, tokens: Tensor, mask: Tensor, contact: Tensor) -> Tensor:
        mask = mask.bool()
        hidden = self.projection(tokens)
        adjacency = (contact < 3).float()  # bins 0-2 => <8 A
        valid = mask[:, :, None] & mask[:, None, :]
        adjacency = adjacency * valid.float()
        adjacency = torch.maximum(adjacency, adjacency.transpose(1, 2))
        eye = torch.eye(adjacency.shape[1], device=adjacency.device).unsqueeze(0)
        adjacency = torch.maximum(adjacency, eye)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        adjacency = adjacency / degree
        for layer in self.layers:
            hidden = hidden + layer(torch.bmm(adjacency, hidden))
        return self.output_norm(hidden).masked_fill(~mask.unsqueeze(-1), 0.0)


class PocketContactEncoder(nn.Module):
    """Project pocket tokens and fuse contact-biased attention with a GCN."""

    def __init__(
        self,
        input_dim: int = 480,
        dimension: int = 384,
        heads: int = 8,
        dropout: float = 0.1,
        layers: int = 2,
        contact_bins: int = 6,
        graph_layers: int = 2,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, dimension)
        self.blocks = nn.ModuleList(
            [
                ContactBiasedSelfAttention(
                    dimension, heads, dropout, dimension * 4, contact_bins
                )
                for _ in range(layers)
            ]
        )
        self.graph_encoder = PocketGraphEncoder(
            input_dim, dimension, layers=graph_layers, dropout=dropout
        )
        self.output_norm = nn.LayerNorm(dimension)

    def forward(self, tokens: Tensor, mask: Tensor, contact: Tensor) -> Tensor:
        mask = mask.bool()
        if not torch.all(mask.any(dim=1)):
            raise ValueError("每个样本至少需要一个有效 pocket token")
        hidden = self.projection(tokens)
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            hidden = block(hidden, mask, contact)
        graph_hidden = self.graph_encoder(tokens, mask, contact)
        hidden = hidden + graph_hidden
        return self.output_norm(hidden).masked_fill(~mask.unsqueeze(-1), 0.0)
