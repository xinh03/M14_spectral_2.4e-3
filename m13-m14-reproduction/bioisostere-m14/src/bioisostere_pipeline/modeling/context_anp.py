"""MetaPLI-style cross-target retrieval + ANP-lite side branch.

MetaPLI retrieves same-target support compounds and aggregates them with an
Attentive Neural Process.  M12 cold has no same-target labels, so this branch
uses sequence/cluster-disjoint train targets as the support bank: each query
target has K retrieved support pairs (LigUnity protein/ligand embeddings plus
their train ΔpActivity).  The branch cross-attends the query pair to those
context tokens and produces an antisymmetric residual.

The final projection is zero-initialised, so the branch starts as an exact
no-op and cannot break the base M14 model at initialisation.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ContextANPBranch(nn.Module):
    def __init__(
        self,
        dimension: int = 384,
        context_dim: int = 387,
        hidden: int = 128,
        dropout: float = 0.1,
        *,
        topk: int = 16,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        self.hidden = hidden
        self.topk = topk
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.query_encoder = nn.Sequential(
            nn.LayerNorm(dimension * 2),
            nn.Linear(dimension * 2, hidden),
            nn.SiLU(),
        )
        self.attn = nn.MultiheadAttention(hidden, 4, dropout=dropout, batch_first=True)
        self.latent_mu = nn.Linear(hidden * 2, hidden)
        self.latent_logvar = nn.Linear(hidden * 2, hidden)
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        source: Tensor,
        destination: Tensor,
        batch: Mapping[str, Tensor],
    ) -> Tensor:
        if "context_tokens" not in batch or "context_mask" not in batch:
            return source.new_zeros((source.shape[0], self.dimension))
        context = batch["context_tokens"].float()
        mask = batch["context_mask"].bool()
        if context.shape[1] == 0 or not bool(mask.any()):
            return source.new_zeros((source.shape[0], self.dimension))
        hidden = self.context_encoder(context)
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        # MultiheadAttention returns NaN when every key is masked; use a
        # zero-valued dummy key for rows without context and mask the output.
        safe_mask = mask.clone()
        empty = ~mask.any(dim=1)
        if bool(empty.any()):
            safe_mask[empty, 0] = True
        query = self.query_encoder(torch.cat([source, destination], dim=-1))
        attended, _ = self.attn(
            query.unsqueeze(1),
            hidden,
            hidden,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        attended = attended.squeeze(1)
        pooled = (hidden * safe_mask.unsqueeze(-1)).sum(1) / safe_mask.sum(1, keepdim=True).clamp_min(1)
        joint = torch.cat([attended, pooled], dim=-1)
        mu = self.latent_mu(joint)
        logvar = self.latent_logvar(joint).clamp(-8.0, 8.0)
        if self.training:
            eps = torch.randn_like(mu)
            latent = mu + eps * torch.exp(0.5 * logvar)
        else:
            latent = mu
        residual = self.decoder(torch.cat([attended, latent], dim=-1))
        residual = residual * self.gate.to(residual.dtype)
        available = batch.get("context_available")
        if available is not None:
            residual = residual * available.float().unsqueeze(-1)
        return residual
