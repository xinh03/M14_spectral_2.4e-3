"""Optimal-transport cross-attention blocks.

Both blocks keep the interface of the project's ``PreLNCrossAttentionBlock``::

    forward(query [B, Tq, D], context [B, Tc, D], context_mask [B, Tc]) -> [B, Tq, D]

so they are drop-in replacements.  ``query_mask`` is optional and, when
provided, is used to keep padding tokens out of the transport marginals.

Two integration modes are supported:

``ot_replace``
    The softmax attention is replaced by a multi-head Sinkhorn transport plan.

``ot_hybrid``
    The original softmax attention is kept unchanged and a zero-initialised
    gated OT branch is added.  At initialisation the gate is exactly zero, so
    the block is numerically identical to the baseline block (and shares its
    parameter names), while the OT branch can be learned into the model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .sinkhorn import sinkhorn_log


def cosine_cost(query: Tensor, key: Tensor, *, temperature: float = 1.0) -> Tensor:
    """Pairwise cosine distance in ``[0, 2]``.

    Cosine is scale-robust, which matters when protein latents and atom tokens
    have different norms.  ``temperature`` multiplies the cost (larger values
    make the transport plan sharper).
    """
    query = F.normalize(query, dim=-1, eps=1.0e-6)
    key = F.normalize(key, dim=-1, eps=1.0e-6)
    cost = 1.0 - torch.matmul(query, key.transpose(-1, -2))
    return (cost * float(temperature)).clamp(min=0.0, max=2.0 * float(temperature))


class TransportAttention(nn.Module):
    """Multi-head attention whose weights are a Sinkhorn transport plan."""

    def __init__(
        self,
        dimension: int,
        heads: int = 8,
        *,
        epsilon: float = 0.1,
        iterations: int = 20,
        unbalanced: bool = False,
        rho: float = 1.0,
        temperature: float = 1.0,
        normalize_rows: bool = True,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")
        self.dimension = int(dimension)
        self.heads = int(heads)
        self.head_dim = self.dimension // self.heads
        self.epsilon = float(epsilon)
        self.iterations = int(iterations)
        self.unbalanced = bool(unbalanced)
        self.rho = float(rho)
        self.temperature = float(temperature)
        self.normalize_rows = bool(normalize_rows)
        self.use_checkpoint = bool(use_checkpoint)
        if self.iterations < 1:
            raise ValueError("iterations must be at least 1")

        self.q_proj = nn.Linear(dimension, dimension)
        self.k_proj = nn.Linear(dimension, dimension)
        self.v_proj = nn.Linear(dimension, dimension)
        self.out_proj = nn.Linear(dimension, dimension)

    def _split_heads(self, values: Tensor) -> Tensor:
        batch, length, _ = values.shape
        return values.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def _plan(
        self,
        cost: Tensor,
        query_mask: Tensor | None,
        key_mask: Tensor | None,
    ) -> Tensor:
        return sinkhorn_log(
            cost,
            epsilon=self.epsilon,
            iterations=self.iterations,
            query_mask=query_mask,
            key_mask=key_mask,
            unbalanced=self.unbalanced,
            rho=self.rho,
            normalize_rows=self.normalize_rows,
        )

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        context_mask: Tensor,
        query_mask: Tensor | None = None,
    ) -> Tensor:
        batch, n_query, _ = query.shape
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(context))
        v = self._split_heads(self.v_proj(context))

        key_mask = context_mask.to(torch.bool).unsqueeze(1).expand(-1, self.heads, -1)
        if query_mask is not None:
            query_mask = query_mask.to(torch.bool).unsqueeze(1).expand(
                -1, self.heads, -1
            )

        # Cost construction and the Sinkhorn recursion must stay in fp32 even
        # when the surrounding model runs under bf16 autocast.
        with torch.autocast(device_type=query.device.type, enabled=False):
            cost = cosine_cost(q.float(), k.float(), temperature=self.temperature)
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                plan = checkpoint(
                    self._plan, cost, query_mask, key_mask, use_reentrant=False
                )
            else:
                plan = self._plan(cost, query_mask, key_mask)
            update = torch.einsum("bhqk,bhkd->bqhd", plan, v.float())

        update = update.reshape(batch, n_query, self.dimension).to(query.dtype)
        return self.out_proj(update)


class _PreLNTransformerMixin:
    """Shared pre-LN residual + FFN wrapper (matches the baseline block)."""

    def _build_ffn(self, dimension: int, dropout: float, ffn_dim: int) -> None:
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dimension)
        self.ffn = nn.Sequential(
            nn.Linear(dimension, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dimension),
            nn.Dropout(dropout),
        )

    def _residual(self, query: Tensor, update: Tensor) -> Tensor:
        hidden = query + self.attention_dropout(update)
        return hidden + self.ffn(self.ffn_norm(hidden))


class OTTransportAttentionBlock(nn.Module, _PreLNTransformerMixin):
    """Drop-in replacement: Sinkhorn transport plan instead of softmax."""

    def __init__(
        self,
        dimension: int = 512,
        heads: int = 8,
        dropout: float = 0.1,
        ffn_dim: int = 1536,
        *,
        epsilon: float = 0.1,
        iterations: int = 20,
        unbalanced: bool = False,
        rho: float = 1.0,
        temperature: float = 1.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.query_norm = nn.LayerNorm(dimension)
        self.context_norm = nn.LayerNorm(dimension)
        self.attention = TransportAttention(
            dimension,
            heads,
            epsilon=epsilon,
            iterations=iterations,
            unbalanced=unbalanced,
            rho=rho,
            temperature=temperature,
            use_checkpoint=use_checkpoint,
        )
        self._build_ffn(dimension, dropout, ffn_dim)

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        context_mask: Tensor,
        query_mask: Tensor | None = None,
    ) -> Tensor:
        update = self.attention(
            self.query_norm(query),
            self.context_norm(context),
            context_mask,
            query_mask=query_mask,
        )
        return self._residual(query, update)


class HybridOTCrossAttentionBlock(nn.Module, _PreLNTransformerMixin):
    """Softmax attention plus a zero-initialised gated OT residual branch."""

    def __init__(
        self,
        dimension: int = 512,
        heads: int = 8,
        dropout: float = 0.1,
        ffn_dim: int = 1536,
        *,
        epsilon: float = 0.1,
        iterations: int = 20,
        unbalanced: bool = False,
        rho: float = 1.0,
        temperature: float = 1.0,
        hybrid_init: float = 0.0,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        # Keep construction order identical to the baseline block so the
        # global RNG stream and the baseline parameter names are preserved.
        self.query_norm = nn.LayerNorm(dimension)
        self.context_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )
        self._build_ffn(dimension, dropout, ffn_dim)

        # The OT branch is an addition, not part of the baseline parameter
        # set.  Fork the RNG so its initialisation cannot shift subsequent
        # baseline blocks.
        with torch.random.fork_rng(devices=[]):
            self.transport = TransportAttention(
                dimension,
                heads,
                epsilon=epsilon,
                iterations=iterations,
                unbalanced=unbalanced,
                rho=rho,
                temperature=temperature,
                use_checkpoint=use_checkpoint,
            )
        self.transport_gate = nn.Parameter(torch.tensor(float(hybrid_init)))

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        context_mask: Tensor,
        query_mask: Tensor | None = None,
    ) -> Tensor:
        query_norm = self.query_norm(query)
        context_norm = self.context_norm(context)
        base, _ = self.attention(
            query_norm,
            context_norm,
            context_norm,
            key_padding_mask=~context_mask,
            need_weights=False,
        )
        transport = self.transport(
            query_norm, context_norm, context_mask, query_mask=query_mask
        )
        # Keep the update in the surrounding autocast dtype.  Casting the gate
        # (which stays fp32 for stable gradients) before multiplying avoids
        # promoting the whole residual stream to fp32 under bf16 autocast.
        update = base + transport.to(base.dtype) * self.transport_gate.to(base.dtype)
        return self._residual(query, update)


def make_cross_block(
    baseline_cls,
    dimension: int = 512,
    heads: int = 8,
    dropout: float = 0.1,
    ffn_dim: int = 1536,
    *,
    interaction_module: str = "attention",
    ot_epsilon: float = 0.1,
    ot_iterations: int = 20,
    ot_unbalanced: bool = False,
    ot_rho: float = 1.0,
    ot_temperature: float = 1.0,
    ot_hybrid_init: float = 0.0,
    ot_checkpoint: bool = False,
):
    """Build a baseline or OT interaction block.

    ``baseline_cls`` is supplied by the caller (the V5 and M14 trees each have
    their own copy), which keeps this shared package free of cross-package
    imports.
    """
    module = str(interaction_module or "attention").lower()
    if module in {"attention", "softmax", "baseline"}:
        return baseline_cls(dimension, heads, dropout, ffn_dim)
    kwargs = {
        "epsilon": float(ot_epsilon),
        "iterations": int(ot_iterations),
        "unbalanced": bool(ot_unbalanced),
        "rho": float(ot_rho),
        "temperature": float(ot_temperature),
        "use_checkpoint": bool(ot_checkpoint),
    }
    if module in {"ot_replace", "replace", "ot"}:
        return OTTransportAttentionBlock(dimension, heads, dropout, ffn_dim, **kwargs)
    if module in {"ot_hybrid", "hybrid"}:
        return HybridOTCrossAttentionBlock(
            dimension,
            heads,
            dropout,
            ffn_dim,
            hybrid_init=float(ot_hybrid_init),
            **kwargs,
        )
    raise ValueError(
        f"unknown interaction_module {interaction_module!r}; "
        "expected attention, ot_replace, or ot_hybrid"
    )
