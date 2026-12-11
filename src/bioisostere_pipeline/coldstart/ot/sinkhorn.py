"""Log-domain entropic optimal transport with masks.

The implementation is a small, dependency-free Sinkhorn solver used as the
attention normaliser.  It follows the standard log-domain recursion

    f <- lam * (log_mu - logsumexp_j(-C_ij / eps + g_j))
    g <- lam * (log_nu - logsumexp_i(-C_ij / eps + f_i))

with ``lam = 1`` for balanced OT and ``lam = rho / (rho + eps)`` for the
KL-relaxed unbalanced formulation.  Everything runs in ``float32``; callers
cast the transport plan back to the surrounding autocast dtype.
"""

from __future__ import annotations

import torch
from torch import Tensor

# A finite sentinel instead of -inf: masked log-kernel entries contribute
# exactly zero after exponentiation, while ``-inf - -inf`` cannot produce NaN.
_MASKED_LOGIT = -1.0e4
# Invalid marginal positions get a tiny (not zero) weight so ``log`` stays
# finite; the final plan is explicitly zeroed there anyway.
_TINY = 1.0e-30


def _log_marginal(mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return (log weights, number of valid entries) for a boolean mask."""
    valid = mask.to(torch.float32)
    count = valid.sum(dim=-1, keepdim=True)
    weights = valid / count.clamp_min(1.0)
    return torch.log(weights.clamp_min(_TINY)), count


def sinkhorn_log(
    cost: Tensor,
    *,
    epsilon: float = 0.1,
    iterations: int = 20,
    query_mask: Tensor | None = None,
    key_mask: Tensor | None = None,
    unbalanced: bool = False,
    rho: float = 1.0,
    normalize_rows: bool = True,
) -> Tensor:
    """Entropic transport plan for batched cost matrices.

    Parameters
    ----------
    cost:
        ``[..., n_query, n_key]`` non-negative cost matrix (float32).
    epsilon:
        Entropic regularisation.  Cost matrices in ``[0, 2]`` work well with
        ``0.05``-``0.2``; the default ``0.1`` avoids slow convergence.
    iterations:
        Number of Sinkhorn updates.  ``15``-``25`` is sufficient for the small
        interaction matrices used here.
    query_mask / key_mask:
        ``[..., n_query]`` / ``[..., n_key]`` boolean validity masks.  Mass is
        uniform over valid entries.
    unbalanced:
        Use the KL-relaxed unbalanced recursion instead of balanced OT.
    rho:
        Marginal relaxation strength for unbalanced OT.  ``rho -> inf``
        recovers balanced OT; the update factor is ``rho / (rho + epsilon)``.
    normalize_rows:
        Divide each row by its mass so the plan behaves like an attention
        matrix (rows sum to one).  Set to ``False`` to inspect raw transport
        marginals.

    Returns
    -------
    ``[..., n_query, n_key]`` float32 transport plan.  Masked entries are
    exactly zero.  Batches with an empty side return all zeros.
    """

    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if rho <= 0:
        raise ValueError("rho must be positive")

    cost = cost.float()
    original_shape = cost.shape
    if cost.ndim < 2:
        raise ValueError("cost must have at least two dimensions")

    n_query, n_key = original_shape[-2], original_shape[-1]
    query_shape = original_shape[:-2] + (n_query,)
    key_shape = original_shape[:-2] + (n_key,)
    if query_mask is None:
        query_mask = torch.ones(query_shape, dtype=torch.bool, device=cost.device)
    else:
        query_mask = query_mask.to(torch.bool)
        if query_mask.shape != query_shape:
            raise ValueError(
                f"query_mask shape {tuple(query_mask.shape)} != {query_shape}"
            )
    if key_mask is None:
        key_mask = torch.ones(key_shape, dtype=torch.bool, device=cost.device)
    else:
        key_mask = key_mask.to(torch.bool)
        if key_mask.shape != key_shape:
            raise ValueError(
                f"key_mask shape {tuple(key_mask.shape)} != {key_shape}"
            )

    # Give empty batches a dummy valid slot so logsumexp stays finite; the
    # resulting plan is zeroed before returning.
    empty_query = ~query_mask.any(dim=-1, keepdim=True)  # [..., 1]
    empty_key = ~key_mask.any(dim=-1, keepdim=True)      # [..., 1]
    safe_query_mask = query_mask.clone()
    safe_query_mask[..., 0] = safe_query_mask[..., 0] | empty_query.squeeze(-1)
    safe_key_mask = key_mask.clone()
    safe_key_mask[..., 0] = safe_key_mask[..., 0] | empty_key.squeeze(-1)

    log_mu, _ = _log_marginal(safe_query_mask)
    log_nu, _ = _log_marginal(safe_key_mask)

    log_kernel = (-cost / float(epsilon)).masked_fill(
        ~safe_key_mask.unsqueeze(-2), _MASKED_LOGIT
    )
    lam = float(rho / (rho + float(epsilon))) if unbalanced else 1.0

    log_f = torch.zeros_like(log_mu)
    log_g = torch.zeros_like(log_nu)
    for _ in range(iterations):
        log_f = lam * (
            log_mu - torch.logsumexp(log_kernel + log_g.unsqueeze(-2), dim=-1)
        )
        log_g = lam * (
            log_nu - torch.logsumexp(log_kernel + log_f.unsqueeze(-1), dim=-2)
        )

    plan = torch.exp(log_f.unsqueeze(-1) + log_kernel + log_g.unsqueeze(-2))

    # Explicit masks keep padded rows/columns exactly zero even if the finite
    # sentinel leaks a denormal through exp().
    plan = plan.masked_fill(~safe_key_mask.unsqueeze(-2), 0.0)
    plan = plan.masked_fill(~safe_query_mask.unsqueeze(-1), 0.0)

    if normalize_rows:
        plan = plan / plan.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        plan = plan.masked_fill(~safe_key_mask.unsqueeze(-2), 0.0)

    # Empty sides must return exact zeros, not a dummy slot's mass.
    plan = torch.where(empty_query.unsqueeze(-1), torch.zeros_like(plan), plan)
    plan = torch.where(empty_key.unsqueeze(-2), torch.zeros_like(plan), plan)

    return plan
