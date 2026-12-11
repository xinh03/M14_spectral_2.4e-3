"""All-atom contact-MDN side branch for M14-family pair models.

This borrows the useful part of GenScore's architecture without using its
weights: a ligand atom graph + all-atom pocket, local ligand-pocket contacts,
an MDN over contact distances, and auxiliary atom/bond reconstruction.  The
branch only activates where PBCNet2 template complexes exist; the final side
bias is zero-initialised so adding it starts as an exact no-op.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

MAX_LIGAND = 80
MAX_POCKET = 256
ATOM_VOCAB = 128
BOND_VOCAB = 5


def _rbf(distance: Tensor, centres: Tensor) -> Tensor:
    width = (centres[1] - centres[0]).clamp_min(1e-3)
    return torch.exp(-((distance.unsqueeze(-1) - centres) ** 2) / (2.0 * width**2))


class ContactMDNBranch(nn.Module):
    def __init__(
        self,
        dimension: int = 384,
        hidden: int = 128,
        dropout: float = 0.1,
        *,
        topk: int = 8,
        n_gaussians: int = 5,
        max_ligand: int = MAX_LIGAND,
        max_pocket: int = MAX_POCKET,
    ) -> None:
        super().__init__()
        self.dimension = dimension
        self.hidden = hidden
        self.topk = topk
        self.n_gaussians = n_gaussians
        self.max_ligand = max_ligand
        self.max_pocket = max_pocket

        self.atom_embedding = nn.Embedding(ATOM_VOCAB, hidden)
        self.bond_embedding = nn.Embedding(BOND_VOCAB, hidden)
        self.pocket_embedding = nn.Embedding(ATOM_VOCAB, hidden)
        self.ligand_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(2)
            ]
        )
        self.pocket_mlp = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.centres = nn.Parameter(torch.linspace(1.5, 8.0, 12), requires_grad=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + 12 + 1, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.pi_head = nn.Linear(hidden, n_gaussians)
        self.mu_head = nn.Linear(hidden, n_gaussians)
        self.log_sigma_head = nn.Linear(hidden, n_gaussians)
        self.score_mlp = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dimension * 2),
        )
        # Zero-init gate: the branch is an exact no-op at step 0.
        self.gate = nn.Parameter(torch.zeros(1))
        self.atom_head = nn.Linear(hidden, ATOM_VOCAB)
        self.bond_head = nn.Linear(hidden * 2, BOND_VOCAB)

    @staticmethod
    def _pad_masks(batch: Mapping[str, Tensor], side: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        lig_type = batch[f"contact_lig_type_{side}"].long()
        lig_xyz = batch[f"contact_lig_xyz_{side}"].float()
        lig_mask = batch[f"contact_lig_mask_{side}"].bool()
        available = batch[f"contact_available_{side}"].bool()
        return lig_type, lig_xyz, lig_mask, available

    def _ligand_encoder(
        self,
        lig_type: Tensor,
        lig_xyz: Tensor,
        lig_mask: Tensor,
        bond_index: Tensor,
        bond_type: Tensor,
        bond_mask: Tensor,
    ) -> Tensor:
        hidden = self.atom_embedding(lig_type.clamp(0, ATOM_VOCAB - 1))
        batch, length, _ = hidden.shape
        offsets = torch.arange(batch, device=hidden.device).view(batch, 1, 1) * length
        for layer in self.ligand_layers:
            flat = hidden.reshape(batch * length, hidden.shape[-1])
            message = torch.zeros_like(flat)
            degree = torch.zeros((batch * length, 1), device=hidden.device, dtype=flat.dtype)
            if bond_index.numel():
                src = (bond_index[:, 0, :] + offsets[:, 0, :]).reshape(-1)
                dst = (bond_index[:, 1, :] + offsets[:, 0, :]).reshape(-1)
                valid = bond_mask.reshape(-1)
                edge = self.bond_embedding(
                    bond_type.clamp(0, BOND_VOCAB - 1).reshape(-1)
                )
                msg = layer(flat[src] + edge).to(message.dtype)
                message.index_add_(0, dst, msg * valid.unsqueeze(-1).to(message.dtype))
                degree.index_add_(0, dst, valid.unsqueeze(-1).to(degree.dtype))
            hidden = (flat + message / degree.clamp_min(1.0)).reshape(batch, length, -1)
            hidden = hidden.masked_fill(~lig_mask.unsqueeze(-1), 0.0)
        return hidden

    def _side(
        self,
        batch: Mapping[str, Tensor],
        side: str,
        pocket_hidden: Tensor,
        pocket_xyz: Tensor,
        pocket_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        lig_type, lig_xyz, lig_mask, available = self._pad_masks(batch, side)
        bond_index = batch[f"contact_bond_index_{side}"].long()
        bond_type = batch[f"contact_bond_type_{side}"].long()
        bond_mask = batch[f"contact_bond_mask_{side}"].bool()
        ligand_hidden = self._ligand_encoder(
            lig_type, lig_xyz, lig_mask, bond_index, bond_type, bond_mask
        )

        # [B, L, P] distances, then K nearest pocket atoms per ligand atom.
        diff = lig_xyz[:, :, None, :] - pocket_xyz[:, None, :, :]
        distance = torch.linalg.norm(diff, dim=-1)
        valid = lig_mask[:, :, None] & pocket_mask[:, None, :] & available[:, None, None]
        distance = distance.masked_fill(~valid, 1e4)
        k = min(self.topk, pocket_xyz.shape[1])
        nearest = distance.topk(k, dim=-1, largest=False)
        index = nearest.indices
        gather_pocket = pocket_hidden[:, None, :, :].expand(
            -1, lig_xyz.shape[1], -1, -1
        )
        pair_pocket = torch.gather(
            gather_pocket,
            2,
            index.unsqueeze(-1).expand(-1, -1, -1, pocket_hidden.shape[-1]),
        )
        pair_ligand = ligand_hidden.unsqueeze(2).expand_as(pair_pocket)
        pair_distance = nearest.values
        pair_mask = valid.gather(2, index) & (pair_distance < 8.0)
        pair_input = torch.cat(
            [
                pair_ligand,
                pair_pocket,
                _rbf(pair_distance, self.centres.to(pair_distance.dtype)),
                pair_distance.unsqueeze(-1),
            ],
            dim=-1,
        )
        pair_hidden = self.pair_mlp(pair_input)
        pi = self.pi_head(pair_hidden).softmax(-1)
        mu = F.softplus(self.mu_head(pair_hidden)) + 0.2
        sigma = F.softplus(self.log_sigma_head(pair_hidden)) + 0.2
        target = pair_distance.unsqueeze(-1)
        log_prob = -0.5 * ((target - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * math.log(2 * math.pi)
        nll = -torch.logsumexp(torch.log(pi + 1e-8) + log_prob, dim=-1)
        nll = nll.masked_select(pair_mask)
        mdn_loss = nll.mean() if nll.numel() else nll.new_zeros(())
        # Contact probability mass below 5 A.
        z = (5.0 - mu) / sigma
        below = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        contact = (pi * below).sum(-1)
        contact = contact.masked_fill(~pair_mask, 0.0).sum(dim=(1, 2))
        contact = contact / lig_mask.sum(-1).clamp_min(1.0)

        # Auxiliary atom/bond reconstruction on valid ligand atoms/edges.
        atom_logits = self.atom_head(ligand_hidden)
        atom_loss = F.cross_entropy(
            atom_logits[lig_mask].float(),
            lig_type[lig_mask],
            reduction="mean",
        ) if bool(lig_mask.any()) else atom_logits.new_zeros(())
        if bool(bond_mask.any()):
            src_all = bond_index[:, 0, :]
            dst_all = bond_index[:, 1, :]
            batch_index = torch.arange(ligand_hidden.shape[0], device=ligand_hidden.device)[:, None].expand_as(src_all)
            src = src_all[bond_mask]
            dst = dst_all[bond_mask]
            b_idx = batch_index[bond_mask]
            bond_logits = self.bond_head(
                torch.cat([ligand_hidden[b_idx, src], ligand_hidden[b_idx, dst]], -1)
            )
            bond_loss = F.cross_entropy(
                bond_logits.float(), bond_type[bond_mask].clamp(0, BOND_VOCAB - 1)
            )
        else:
            bond_loss = atom_loss.new_zeros(())
        return contact, mdn_loss, atom_loss, bond_loss

    def forward(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Return (side_bias_a, side_bias_b, aux_loss)."""
        required = {
            "contact_lig_type_a", "contact_lig_type_b",
            "contact_available_a", "contact_available_b",
            "contact_pocket_type", "contact_pocket_xyz", "contact_pocket_mask",
        }
        if not required <= set(batch):
            zeros = batch["source_tokens"].new_zeros((batch["source_tokens"].shape[0], self.dimension))
            return zeros, zeros, zeros.new_zeros(())
        pocket_type = batch["contact_pocket_type"].long()
        pocket_xyz = batch["contact_pocket_xyz"].float()
        pocket_mask = batch["contact_pocket_mask"].bool()
        pocket_hidden = self.pocket_mlp(self.pocket_embedding(pocket_type.clamp(0, ATOM_VOCAB - 1)))
        pocket_hidden = pocket_hidden.masked_fill(~pocket_mask.unsqueeze(-1), 0.0)

        result_a = self._side(batch, "a", pocket_hidden, pocket_xyz, pocket_mask)
        result_b = self._side(batch, "b", pocket_hidden, pocket_xyz, pocket_mask)
        ca, mdn_a, atom_a, bond_a = result_a
        cb, mdn_b, atom_b, bond_b = result_b
        available = batch["contact_available_a"].bool() | batch["contact_available_b"].bool()
        if bool(available.any()):
            mdn = 0.5 * (mdn_a + mdn_b)
            atom = 0.5 * (atom_a + atom_b)
            bond = 0.5 * (bond_a + bond_b)
            aux = mdn + 0.02 * atom + 0.02 * bond
        else:
            aux = mdn_a.new_zeros(())
        score = torch.stack([ca, cb, cb - ca], dim=-1)
        bias = self.score_mlp(score) * self.gate.to(score.dtype)
        return bias[:, : self.dimension], bias[:, self.dimension :], aux
