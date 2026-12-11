"""Scale-wise ESM-2 + expected-3Di fusion adapter and bridge model.

The adapter pools the ESM and expected-3Di streams at global/regional/key
scales and fuses each scale independently. ``W_out`` is zero-initialised, so at
init the adapter returns ESM-only content; the 3Di path only opens if training
finds it useful.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bidirectional_fragment_model import M13ProbabilisticEndpointDelta
from .heads import masked_bce


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the last-but-one time axis; mask [B,T] bool."""
    weights = mask.to(values.dtype).unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class ThreeDiBridgeAdapter(nn.Module):
    """Build at most 10 protein tokens: 1 global + 8 regional + 1 key."""

    def __init__(
        self,
        *,
        input_dim: int = 480,
        hidden_dim: int = 128,
        n_regions: int = 8,
        key_mode: str = "predicted",
        keyness_aux_weight: float = 0.05,
        control: str = "none",
    ) -> None:
        super().__init__()
        if key_mode not in {"predicted", "confidence", "none"}:
            raise ValueError("key_mode must be predicted/confidence/none")
        if control not in {"none", "esm_only"}:
            raise ValueError("control must be none/esm_only")
        self.n_regions = int(n_regions)
        self.key_mode = key_mode
        self.keyness_aux_weight = float(keyness_aux_weight)
        self.control = control
        self.esm_norm = nn.LayerNorm(input_dim)
        self.di_norm = nn.LayerNorm(input_dim)
        self.W_in = nn.Linear(input_dim, hidden_dim)
        self.W_gate = nn.Linear(input_dim * 2, hidden_dim)
        self.W_out = nn.Linear(hidden_dim, input_dim)
        nn.init.zeros_(self.W_out.weight)
        nn.init.zeros_(self.W_out.bias)
        self.keyness_head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
    def fuse(self, esm_pool: torch.Tensor, di_pool: torch.Tensor) -> torch.Tensor:
        esm_value = self.esm_norm(esm_pool)
        di_value = self.di_norm(di_pool)
        gate = torch.sigmoid(self.W_gate(torch.cat([esm_value, di_value], dim=-1)))
        update = self.W_out(gate * F.gelu(self.W_in(di_value)))
        if self.control == "esm_only":
            # Keep all 3Di parameters in the autograd graph (DDP requires a
            # gradient for every parameter) but make the branch an exact no-op.
            return esm_pool + 0.0 * update
        return esm_pool + update

    def forward(
        self,
        esm_tokens: torch.Tensor,
        expected_tokens: torch.Tensor,
        mask: torch.Tensor,
        *,
        keyness_scores: torch.Tensor | None = None,
        keyness_labels: torch.Tensor | None = None,
        keyness_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if esm_tokens.shape != expected_tokens.shape:
            raise ValueError("ESM/expected-3Di token shapes differ")
        mask = mask.bool()
        if not torch.all(mask.any(dim=1)):
            raise ValueError("every sequence needs at least one valid residue")
        # The adapter runs in fp32; the caller is responsible for the autocast
        # scope, but casting here keeps the cosine/fusion safe.
        esm = esm_tokens.float()
        di = expected_tokens.float()
        esm_norm = self.esm_norm(esm)
        di_norm = self.di_norm(di)
        batch, length = int(esm.shape[0]), int(esm.shape[1])

        global_esm = masked_mean(esm_norm, mask)
        global_di = masked_mean(di_norm, mask)
        global_fused = self.fuse(global_esm, global_di)

        lengths = mask.sum(dim=1).clamp_min(1)
        positions = torch.arange(length, device=esm.device).unsqueeze(0)
        region_ids = (positions * self.n_regions // lengths.unsqueeze(1)).clamp(max=self.n_regions - 1)
        region_tokens = []
        region_valid = []
        for region in range(self.n_regions):
            selected = mask & (region_ids == region)
            pooled_esm = masked_mean(esm_norm, selected)
            pooled_di = masked_mean(di_norm, selected)
            fused = self.fuse(pooled_esm, pooled_di)
            has = selected.any(dim=1)
            fused = torch.where(has.unsqueeze(-1), fused, global_fused)
            region_tokens.append(fused)
            region_valid.append(has)
        regional = torch.stack(region_tokens, dim=1)
        regional_mask = torch.stack(region_valid, dim=1)

        aux_loss: torch.Tensor | None = None
        if self.key_mode == "none":
            return (
                torch.cat([global_fused.unsqueeze(1), regional], dim=1),
                torch.cat(
                    [
                        torch.ones(batch, 1, dtype=torch.bool, device=esm.device),
                        regional_mask,
                    ],
                    dim=1,
                ),
                None,
            )

        if self.key_mode == "predicted":
            keyness_logits = self.keyness_head(esm).squeeze(-1)
            keyness_logits = keyness_logits.masked_fill(~mask, -1e4)
            weights = torch.softmax(keyness_logits, dim=-1)
            if keyness_labels is not None:
                aux_loss = masked_bce(
                    keyness_logits, keyness_labels.long(), mask=keyness_mask
                )
        else:
            if keyness_scores is None:
                raise ValueError("key_mode=confidence requires keyness_scores")
            weights = torch.softmax(keyness_scores.float().masked_fill(~mask, -1e4), dim=-1)
        key_esm = (weights.unsqueeze(-1) * esm_norm).sum(dim=1)
        key_di = (weights.unsqueeze(-1) * di_norm).sum(dim=1)
        key_fused = self.fuse(key_esm, key_di).unsqueeze(1)
        return (
            torch.cat([global_fused.unsqueeze(1), regional, key_fused], dim=1),
            torch.cat(
                [
                    torch.ones(batch, 1, dtype=torch.bool, device=esm.device),
                    regional_mask,
                    torch.ones(batch, 1, dtype=torch.bool, device=esm.device),
                ],
                dim=1,
            ),
            aux_loss,
        )


class M13ThreeDiBridgeDelta(M13ProbabilisticEndpointDelta):
    """M13 with the ESM-2 + expected-3Di multi-scale adapter as its protein path."""

    def __init__(
        self,
        *,
        three_di_key_mode: str = "predicted",
        keyness_aux_weight: float = 0.05,
        three_di_control: str = "none",
        three_di_hidden_dim: int = 128,
        three_di_regions: int = 8,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.three_di_adapter = ThreeDiBridgeAdapter(
            input_dim=480,
            hidden_dim=three_di_hidden_dim,
            n_regions=three_di_regions,
            key_mode=three_di_key_mode,
            keyness_aux_weight=keyness_aux_weight,
            control=three_di_control,
        )

    def _protein_inputs(
        self, batch: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if "protein_expected_3di_tokens" not in batch:
            raise ValueError("3di_bridge model requires protein_expected_3di_tokens")
        with torch.autocast(device_type=batch["protein_tokens"].device.type, enabled=False):
            tokens, mask, aux_loss = self.three_di_adapter(
                batch["protein_tokens"],
                batch["protein_expected_3di_tokens"],
                batch["protein_mask"].bool(),
                keyness_scores=batch.get("protein_keyness"),
                keyness_labels=batch.get("keyness_labels"),
                keyness_mask=batch.get("keyness_mask"),
            )
        return tokens, mask, aux_loss
