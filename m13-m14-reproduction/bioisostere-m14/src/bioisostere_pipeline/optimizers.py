"""Matrix-structured optimizers used by the M14 optimizer study.

Implements the update rules described in

* Manolache & Niepert, "Equivariance Breaks the Learning Rate"
  (arXiv:2609.08381), Section 4.1 and Appendix B:
  block-normalized Adam, spectral normalization (exact SVD or the
  Schatten-16 estimate) and RMS normalization.
* Stupariu & Manolache, "How the Optimizer Shapes Learned Solutions in
  Equivariant Neural Networks" (arXiv:2605.27662): Muon vs Adam.
* Jordan et al., Muon: momentum followed by a polar (Newton-Schulz)
  transform of each 2-D weight update.

M14 is not an e3nn model, so irrep blocks do not exist.  The block
normalization is applied to row chunks of each 2-D weight (``block_rows``),
which keeps the paper's rule "split the update into blocks, reshape each
block to a matrix, and give every non-zero block norm equal to the learning
rate".  ``block_rows<=0`` normalizes the whole weight matrix as one block.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(
    matrix: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Muon's polar transform (5 Newton-Schulz iterations)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = matrix.bfloat16()
    transpose = matrix.size(0) > matrix.size(1)
    if transpose:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transpose:
        x = x.T
    return x


def gram_spectral_norm(matrix: torch.Tensor) -> torch.Tensor:
    """Schatten-16 estimate of the largest singular value (Appendix A).

    ``||B^4||_F^{1/8}`` with ``B = U U^T`` (or ``U^T U`` when that is
    smaller) is an upper bound on ``sigma_max(U)`` that needs two matmuls
    instead of an SVD.
    """
    m, n = matrix.shape
    if m <= n:
        gram = matrix @ matrix.T
    else:
        gram = matrix.T @ matrix
    gram2 = gram @ gram
    gram4 = gram2 @ gram2
    return (gram4.pow(2).sum().sqrt() + 1e-12).pow(1.0 / 8.0)


class MuonAdamW(Optimizer):
    """Muon for 2-D weights, AdamW for biases, norms and other parameters."""

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if parameter.ndim == 2 and min(parameter.shape) > 1:
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = torch.zeros_like(parameter)
                        state["momentum_buffer"] = buffer
                    buffer.lerp_(gradient, 1 - group["momentum"])
                    update = (
                        gradient.lerp(buffer, group["momentum"])
                        if group["nesterov"]
                        else buffer
                    )
                    update = zeropower_via_newtonschulz5(
                        update, steps=group["ns_steps"]
                    ).to(parameter.dtype)
                    update = update * max(1.0, parameter.size(0) / parameter.size(1)) ** 0.5
                    if wd:
                        parameter.mul_(1 - lr * wd)
                    parameter.add_(update, alpha=-lr)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(parameter)
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(
                        gradient, gradient, value=1 - beta2
                    )
                    bias_correction1 = 1 - beta1 ** state["step"]
                    bias_correction2 = 1 - beta2 ** state["step"]
                    denominator = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(
                        group["eps"]
                    )
                    if wd:
                        parameter.mul_(1 - lr * wd)
                    parameter.addcdiv_(
                        exp_avg,
                        denominator,
                        value=-lr / bias_correction1,
                    )
        return loss


class BlockNormalizedAdamW(Optimizer):
    """Adam with each row-block update rescaled to a fixed norm.

    ``norm="spectral"`` sets ``||delta W_block||_2 = lr`` (Schatten-16
    estimate), ``norm="rms"`` sets ``RMS(delta W_block) = lr``.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        norm: str = "spectral",
        block_rows: int = 64,
    ) -> None:
        if norm not in {"spectral", "rms"}:
            raise ValueError(f"unknown block norm: {norm}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            norm=norm,
            block_rows=block_rows,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]
            norm_kind = group["norm"]
            block_rows = group["block_rows"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"] += 1
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(gradient, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(
                    gradient, gradient, value=1 - beta2
                )
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]
                update = exp_avg / bias_correction1
                update = update / (
                    (exp_avg_sq / bias_correction2).sqrt() + group["eps"]
                )
                if wd:
                    parameter.mul_(1 - lr * wd)
                if parameter.ndim == 2 and block_rows > 0:
                    delta = torch.empty_like(update)
                    for start in range(0, update.size(0), block_rows):
                        end = min(start + block_rows, update.size(0))
                        block = update[start:end].float()
                        if norm_kind == "spectral":
                            scale = gram_spectral_norm(block)
                        else:
                            scale = block.pow(2).mean().sqrt()
                        if float(scale) == 0.0:
                            delta[start:end] = 0
                        else:
                            delta[start:end] = (block / scale).to(update.dtype)
                    parameter.add_(delta, alpha=-lr)
                else:
                    parameter.add_(update, alpha=-lr)
        return loss


def _default_lr_scale(name: str) -> float:
    # Spectral normalization fixes the spectral norm of the update, so the
    # per-entry step is ~lr/sqrt(block_rows); scale by sqrt(block_rows).
    # Muon updates have entry RMS ~1/sqrt(fan); scale to AdamW-like RMS.
    return {
        "adamw": 1.0,
        "muon": 30.0,
        "block_adam_spectral": 8.0,
        "block_adam_rms": 1.0,
    }[name]


def build_optimizer(param_groups, args):
    """Build the optimizer selected by ``args.optimizer``.

    ``args.optimizer_lr_scale`` overrides the per-mode default scale.
    """
    name = getattr(args, "optimizer", "adamw")
    scale = getattr(args, "optimizer_lr_scale", None)
    if scale is None:
        scale = _default_lr_scale(name)
    groups = []
    for group in param_groups:
        item = dict(group)
        item["lr"] = float(group["lr"]) * scale
        groups.append(item)
    weight_decay = float(getattr(args, "weight_decay", 1e-4))
    if name == "adamw":
        return torch.optim.AdamW(groups, weight_decay=weight_decay)
    if name == "muon":
        return MuonAdamW(
            groups,
            momentum=float(getattr(args, "muon_momentum", 0.95)),
            ns_steps=int(getattr(args, "muon_ns_steps", 5)),
            weight_decay=weight_decay,
        )
    if name == "block_adam_spectral":
        return BlockNormalizedAdamW(
            groups,
            norm="spectral",
            block_rows=int(getattr(args, "block_rows", 64)),
            weight_decay=weight_decay,
        )
    if name == "block_adam_rms":
        return BlockNormalizedAdamW(
            groups,
            norm="rms",
            block_rows=int(getattr(args, "block_rows", 64)),
            weight_decay=weight_decay,
        )
    raise ValueError(f"unknown optimizer: {name}")
