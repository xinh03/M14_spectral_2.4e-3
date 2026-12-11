"""3Di prediction head and sequence-only keyness head.

The 3Di head maps frozen ESM-2 per-residue states to a normalised embedding,
then classifies by cosine similarity against frozen SaProt 3Di prototypes. The
expected embedding is ``softmax(cosine logits) @ prototypes``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DI_STATE_COUNT


@dataclass
class ThreeDiOutput:
    embedding: torch.Tensor
    logits: torch.Tensor
    probabilities: torch.Tensor
    expected: torch.Tensor
    confidence: torch.Tensor
    entropy: torch.Tensor


class _DilatedResidualBlock(nn.Module):
    def __init__(self, channels: int, *, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=padding, dilation=dilation
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, C, L]
        residual = hidden
        update = self.norm(hidden.transpose(1, 2)).transpose(1, 2)
        update = F.gelu(update)
        update = self.conv(update)
        update = self.dropout(update)
        return residual + update


class ThreeDiHead(nn.Module):
    """ESM-2 residue states -> normalised embedding -> cosine 3Di classifier."""

    def __init__(
        self,
        input_dim: int = 480,
        hidden_dim: int = 192,
        *,
        kernel_size: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.1,
        initial_temperature: float = 0.1,
        prototypes: torch.Tensor | None = None,
    ):
        super().__init__()
        if prototypes is not None:
            prototypes = torch.as_tensor(prototypes, dtype=torch.float32)
            if prototypes.shape != (DI_STATE_COUNT, input_dim):
                raise ValueError(
                    f"prototypes must be [{DI_STATE_COUNT},{input_dim}], got {tuple(prototypes.shape)}"
                )
        self.input_norm = nn.LayerNorm(input_dim)
        self.stem = nn.Conv1d(input_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.blocks = nn.ModuleList(
            [
                _DilatedResidualBlock(hidden_dim, kernel_size=kernel_size, dilation=dilation, dropout=dropout)
                for dilation in dilations
            ]
        )
        self.pool_query = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.output = nn.Linear(hidden_dim, input_dim)
        self.log_temperature = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(initial_temperature)))))
        if prototypes is None:
            self.register_buffer("prototypes", torch.zeros(DI_STATE_COUNT, input_dim), persistent=False)
        else:
            self.register_buffer("prototypes", prototypes.clone(), persistent=True)

    def set_prototypes(self, prototypes: torch.Tensor) -> None:
        if prototypes.shape != self.prototypes.shape:
            raise ValueError("prototype shape mismatch")
        self.prototypes.copy_(prototypes.to(self.prototypes.device, dtype=self.prototypes.dtype))

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(0.01, 1.0)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> ThreeDiOutput:
        if tokens.ndim != 3:
            raise ValueError("tokens must be [B,L,D]")
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device) if mask is None else mask.bool()
        if not torch.all(mask.any(dim=1)):
            raise ValueError("every sequence must contain at least one valid residue")
        hidden = self.input_norm(tokens).transpose(1, 2)  # [B,C,L]
        hidden = self.stem(hidden)
        hidden = F.gelu(hidden)
        for block in self.blocks:
            hidden = block(hidden)
        # Single-query masked attention pool, then broadcast-add.
        scores = torch.einsum("bcl,c->bl", hidden, self.pool_query)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum("bl,bcl->bc", weights, hidden)
        hidden = hidden + pooled.unsqueeze(-1)
        embedding = self.output(hidden.transpose(1, 2))
        embedding = F.normalize(embedding, dim=-1, eps=1e-6)
        prototypes = F.normalize(self.prototypes, dim=-1, eps=1e-6)
        logits = (embedding @ prototypes.transpose(0, 1)) / self.temperature()
        probabilities = torch.softmax(logits, dim=-1)
        expected = probabilities @ self.prototypes
        confidence = probabilities.max(dim=-1).values
        entropy = -(probabilities.clamp_min(1e-12).log() * probabilities).sum(dim=-1)
        return ThreeDiOutput(
            embedding=embedding,
            logits=logits,
            probabilities=probabilities,
            expected=expected,
            confidence=confidence,
            entropy=entropy,
        )


class KeynessHead(nn.Module):
    """Sequence-only per-residue pocket probability (logits)."""

    def __init__(
        self,
        input_dim: int = 480,
        hidden_dim: int = 128,
        *,
        kernel_size: int = 7,
        dilations: tuple[int, ...] = (1, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.stem = nn.Conv1d(input_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.blocks = nn.ModuleList(
            [
                _DilatedResidualBlock(hidden_dim, kernel_size=kernel_size, dilation=dilation, dropout=dropout)
                for dilation in dilations
            ]
        )
        self.output = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError("tokens must be [B,L,D]")
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device) if mask is None else mask.bool()
        hidden = self.input_norm(tokens).transpose(1, 2)
        hidden = F.gelu(self.stem(hidden))
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.output(hidden).squeeze(1)
        return logits.masked_fill(~mask, 0.0)


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.05,
    ignore_index: int = 255,
) -> torch.Tensor:
    if mask is not None:
        labels = labels.masked_fill(~mask.bool(), ignore_index)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1).long(),
        weight=class_weights,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    pos_weight: torch.Tensor | None = None,
    ignore_index: int = 255,
) -> torch.Tensor:
    if mask is not None:
        targets = targets.masked_fill(~mask.bool(), ignore_index)
    valid = targets != ignore_index
    if not torch.any(valid):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[valid].float(), targets[valid].float(), pos_weight=pos_weight
    )
