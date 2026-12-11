"""M12/M13 Ki/Kd 端点任务、概率损失和严格方向约束。"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .models import MultitaskOutput, swap_directional_logits


ENDPOINT_NAMES = ("Ki", "Kd")
ORDINAL_FIVE_CLASS_NAMES = (
    "strong_decrease",
    "moderate_decrease",
    "conserved",
    "moderate_increase",
    "strong_increase",
)
ORDINAL_FIVE_SWAP_PERMUTATION = (4, 3, 2, 1, 0)
ORDINAL_FIVE_BOUNDARIES = (-1.0, -0.3, 0.3, 1.0)


def normal_five_class_probabilities(
    mean: Tensor,
    log_variance: Tensor,
    *,
    boundaries: Sequence[float] = ORDINAL_FIVE_BOUNDARIES,
    epsilon: float = 1e-7,
) -> Tensor:
    """把同一个高斯预测分布在五个有序区间上的质量作为分类概率。"""
    if mean.ndim != 1 or log_variance.shape != mean.shape:
        raise ValueError("mean/log_variance 必须是等长一维张量")
    if len(boundaries) != 4 or tuple(boundaries) != tuple(sorted(boundaries)):
        raise ValueError("五级分类必须提供四个严格递增边界")
    mean32 = mean.float()
    logvar32 = log_variance.float()
    if not torch.isfinite(mean32).all() or not torch.isfinite(logvar32).all():
        raise ValueError("mean/log_variance 必须为有限数")
    standard_deviation = torch.exp(0.5 * logvar32)
    cutpoints = torch.tensor(boundaries, dtype=mean32.dtype, device=mean32.device)
    cdf = torch.special.ndtr(
        (cutpoints.unsqueeze(0) - mean32.unsqueeze(1))
        / standard_deviation.unsqueeze(1)
    )
    probabilities = torch.cat(
        (
            cdf[:, :1],
            cdf[:, 1:] - cdf[:, :-1],
            1.0 - cdf[:, -1:],
        ),
        dim=1,
    )
    probabilities = probabilities.clamp_min(epsilon)
    return probabilities / probabilities.sum(dim=1, keepdim=True)


def gaussian_observation_nll(
    mean: Tensor,
    log_variance: Tensor,
    truth: Tensor,
    *,
    lower_bound: Tensor | None = None,
    upper_bound: Tensor | None = None,
) -> Tensor:
    """逐样本高斯负对数似然，并支持左/右/区间删失。

    没有边界时 ``truth`` 是精确观测。若提供边界，NaN 表示该侧无界：
    ``(-inf, upper]`` 为左删失，``[lower, +inf)`` 为右删失，两侧有限为
    区间删失。精确标签与删失标签可在一个 batch 中混用；两侧均 NaN 的
    行仍使用 ``truth``。
    """
    if mean.ndim != 1 or log_variance.shape != mean.shape or truth.shape != mean.shape:
        raise ValueError("mean/log_variance/truth 必须是等长一维张量")
    mean32 = mean.float()
    logvar32 = log_variance.float()
    truth32 = truth.float()
    if not torch.isfinite(mean32).all() or not torch.isfinite(logvar32).all():
        raise ValueError("mean/log_variance 必须为有限数")
    if (lower_bound is None) != (upper_bound is None):
        raise ValueError("删失似然必须同时提供 lower_bound 和 upper_bound")
    exact = 0.5 * (
        math.log(2.0 * math.pi)
        + logvar32
        + (truth32 - mean32).square() * torch.exp(-logvar32)
    )
    if lower_bound is None:
        if not torch.isfinite(truth32).all():
            raise ValueError("精确观测 truth 必须为有限数")
        return exact
    if lower_bound.shape != mean.shape or upper_bound.shape != mean.shape:
        raise ValueError("lower_bound/upper_bound 形状必须与 mean 一致")
    lower = lower_bound.float()
    upper = upper_bound.float()
    has_lower = torch.isfinite(lower)
    has_upper = torch.isfinite(upper)
    if torch.any(has_lower & has_upper & (lower >= upper)):
        raise ValueError("区间删失要求 lower_bound < upper_bound")
    sigma = torch.exp(0.5 * logvar32)
    z_lower = (lower - mean32) / sigma
    z_upper = (upper - mean32) / sigma
    losses = exact.clone()
    left = ~has_lower & has_upper
    right = has_lower & ~has_upper
    interval = has_lower & has_upper
    losses[left] = -torch.special.log_ndtr(z_upper[left])
    losses[right] = -torch.special.log_ndtr(-z_lower[right])
    if torch.any(interval):
        selected_lower = z_lower[interval]
        selected_upper = z_upper[interval]
        log_mass = torch.empty_like(selected_lower)
        negative = selected_upper <= 0
        positive = selected_lower >= 0
        crossing = ~(negative | positive)
        if torch.any(negative):
            log_upper = torch.special.log_ndtr(selected_upper[negative])
            log_lower = torch.special.log_ndtr(selected_lower[negative])
            ratio = torch.exp(log_lower - log_upper).clamp_max(1.0 - 1e-7)
            log_mass[negative] = log_upper + torch.log1p(-ratio)
        if torch.any(positive):
            log_survival_lower = torch.special.log_ndtr(-selected_lower[positive])
            log_survival_upper = torch.special.log_ndtr(-selected_upper[positive])
            ratio = torch.exp(
                log_survival_upper - log_survival_lower
            ).clamp_max(1.0 - 1e-7)
            log_mass[positive] = log_survival_lower + torch.log1p(-ratio)
        if torch.any(crossing):
            mass = torch.special.ndtr(selected_upper[crossing]) - torch.special.ndtr(
                selected_lower[crossing]
            )
            log_mass[crossing] = mass.log()
        losses[interval] = -log_mass
    return losses


@torch.inference_mode()
def gaussian_predictive_metrics(
    truth: Sequence[float] | Tensor,
    mean: Sequence[float] | Tensor,
    log_variance: Sequence[float] | Tensor,
) -> dict[str, float]:
    """M13 的 NLL、CRPS 与中心预测区间覆盖率。"""
    y = torch.as_tensor(truth, dtype=torch.float64)
    mu = torch.as_tensor(mean, dtype=torch.float64)
    logvar = torch.as_tensor(log_variance, dtype=torch.float64)
    if y.ndim != 1 or mu.shape != y.shape or logvar.shape != y.shape or y.numel() == 0:
        raise ValueError("概率回归指标要求非空、等长一维输入")
    if not torch.isfinite(y).all() or not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
        raise ValueError("概率回归指标输入必须为有限数")
    sigma = torch.exp(0.5 * logvar)
    z = (y - mu) / sigma
    normal_pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    normal_cdf = torch.special.ndtr(z)
    crps = sigma * (
        z * (2.0 * normal_cdf - 1.0)
        + 2.0 * normal_pdf
        - 1.0 / math.sqrt(math.pi)
    )
    nll = 0.5 * (
        math.log(2.0 * math.pi) + logvar + (y - mu).square() / sigma.square()
    )
    result = {
        "gaussian_nll": float(nll.mean()),
        "crps": float(crps.mean()),
        "mean_standard_deviation": float(sigma.mean()),
        "standardized_residual_rmse": float(z.square().mean().sqrt()),
    }
    for level, quantile in ((80, 1.2815515655446004), (95, 1.959963984540054)):
        half_width = quantile * sigma
        result[f"coverage_{level}"] = float(((y >= mu - half_width) & (y <= mu + half_width)).double().mean())
        result[f"mean_interval_width_{level}"] = float((2.0 * half_width).mean())
    return result


def ordinal_five_class(delta: float) -> int:
    """把连续 Δ 映射到对称五级有序标签；边界合同与 M12 计划一致。"""
    value = float(delta)
    if not np.isfinite(value):
        raise ValueError("Δ 必须为有限数")
    if value < -1.0:
        return 0
    if value < -0.3:
        return 1
    if value <= 0.3:
        return 2
    if value <= 1.0:
        return 3
    return 4


def ordinal_five_classes(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """向量化五级标签，返回 int64 数组。"""
    delta = np.asarray(values, dtype=np.float64)
    if delta.ndim != 1 or not np.isfinite(delta).all():
        raise ValueError("Δ 数组必须是一维有限数")
    labels = np.full(delta.shape, 2, dtype=np.int64)
    labels[delta < -1.0] = 0
    labels[(delta >= -1.0) & (delta < -0.3)] = 1
    labels[(delta > 0.3) & (delta <= 1.0)] = 3
    labels[delta > 1.0] = 4
    return labels


def reverse_ordinal_five_labels(labels: Tensor) -> Tensor:
    """返回 A/B 交换后的五级标签。"""
    if labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("labels 必须是整数张量")
    if torch.any((labels < 0) | (labels > 4)):
        raise ValueError("五级标签必须位于 [0,4]")
    return 4 - labels


class EndpointAwareOrdinalResidualHead(nn.Module):
    """共享基线 + Ki/Kd 残差回归，以及共享端点感知五级分类。

    回归共享分量和端点残差分别执行 A/B 反对称化；分类执行固定
    ``[4,3,2,1,0]`` 方向置换，因此结构上精确满足方向合同。
    """

    def __init__(
        self,
        representation_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        endpoint_count: int = 2,
        class_count: int = 5,
        predict_log_variance: bool = False,
    ) -> None:
        super().__init__()
        if endpoint_count != 2:
            raise ValueError("M12 当前端点合同固定为 Ki/Kd 两类")
        if class_count != 5:
            raise ValueError("M12 当前分类合同固定为五级有序分类")
        self.endpoint_count = endpoint_count
        self.class_count = class_count
        self.predict_log_variance = predict_log_variance
        self.trunk = nn.Sequential(
            nn.Linear(representation_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shared_regression_head = nn.Linear(hidden_dim, 1)
        self.endpoint_residual_head = nn.Linear(hidden_dim, endpoint_count)
        self.classification_head = nn.Linear(hidden_dim, class_count)
        self.endpoint_class_bias = nn.Embedding(endpoint_count, class_count)
        self.log_variance_head = (
            nn.Linear(hidden_dim, endpoint_count) if predict_log_variance else None
        )
        nn.init.zeros_(self.endpoint_residual_head.weight)
        nn.init.zeros_(self.endpoint_residual_head.bias)
        nn.init.zeros_(self.endpoint_class_bias.weight)

    def _raw(
        self, ordered_representation: Tensor, endpoint_index: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        hidden = self.trunk(ordered_representation)
        shared = self.shared_regression_head(hidden).squeeze(-1)
        residual_all = self.endpoint_residual_head(hidden)
        residual = residual_all.gather(1, endpoint_index[:, None]).squeeze(1)
        logits = self.classification_head(hidden) + self.endpoint_class_bias(
            endpoint_index
        )
        log_variance = None
        if self.log_variance_head is not None:
            log_variance = self.log_variance_head(hidden).gather(
                1, endpoint_index[:, None]
            ).squeeze(1)
        return shared, residual, logits, log_variance

    def forward(
        self,
        representation_ab: Tensor,
        representation_ba: Tensor,
        endpoint_index: Tensor | None = None,
    ) -> MultitaskOutput:
        if endpoint_index is None:
            raise ValueError("端点感知任务头必须显式提供 endpoint_index")
        endpoint_index = endpoint_index.long()
        if endpoint_index.ndim != 1 or endpoint_index.shape[0] != representation_ab.shape[0]:
            raise ValueError("endpoint_index 必须是与 batch 等长的一维张量")
        if torch.any((endpoint_index < 0) | (endpoint_index >= self.endpoint_count)):
            raise ValueError("endpoint_index 只能为 0(Ki) 或 1(Kd)")
        shared_ab, residual_ab, logits_ab, logvar_ab = self._raw(
            representation_ab, endpoint_index
        )
        shared_ba, residual_ba, logits_ba, logvar_ba = self._raw(
            representation_ba, endpoint_index
        )
        shared = 0.5 * (shared_ab - shared_ba)
        residual = 0.5 * (residual_ab - residual_ba)
        logits = 0.5 * (
            logits_ab
            + swap_directional_logits(logits_ba, ORDINAL_FIVE_SWAP_PERMUTATION)
        )
        log_variance = None
        if logvar_ab is not None and logvar_ba is not None:
            log_variance = 0.5 * (logvar_ab + logvar_ba)
        return MultitaskOutput(
            regression=shared + residual,
            logits=logits,
            regression_shared=shared,
            regression_endpoint_residual=residual,
            log_variance=log_variance,
        )


class EndpointAwareGaussianHead(nn.Module):
    """M13 单分布任务头：反对称均值、对称尺度、CDF 五级概率。"""

    def __init__(
        self,
        representation_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        *,
        endpoint_count: int = 2,
        sigma_floor: float = 0.05,
        initial_sigma: float = 0.40,
        scale_mode: str = "heteroscedastic",
        detach_scale_features: bool = False,
        kd_residual_adapter_dim: int = 0,
    ) -> None:
        super().__init__()
        if endpoint_count != 2:
            raise ValueError("M13 当前端点合同固定为 Ki/Kd 两类")
        if sigma_floor <= 0 or initial_sigma <= sigma_floor:
            raise ValueError("必须满足 0 < sigma_floor < initial_sigma")
        if scale_mode not in {"heteroscedastic", "endpoint_constant"}:
            raise ValueError("scale_mode 必须为 heteroscedastic 或 endpoint_constant")
        self.endpoint_count = endpoint_count
        self.sigma_floor = float(sigma_floor)
        self.initial_sigma = float(initial_sigma)
        self.scale_mode = scale_mode
        self.detach_scale_features = bool(detach_scale_features)
        if kd_residual_adapter_dim < 0:
            raise ValueError("kd_residual_adapter_dim 不能为负")
        self.kd_residual_adapter_dim = int(kd_residual_adapter_dim)
        self.trunk = nn.Sequential(
            nn.Linear(representation_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shared_regression_head = nn.Linear(hidden_dim, 1)
        self.endpoint_residual_head = nn.Linear(hidden_dim, endpoint_count)
        nn.init.zeros_(self.endpoint_residual_head.weight)
        nn.init.zeros_(self.endpoint_residual_head.bias)
        if self.kd_residual_adapter_dim:
            self.kd_residual_adapter = nn.Sequential(
                nn.Linear(hidden_dim, self.kd_residual_adapter_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.kd_residual_adapter_dim, 1),
            )
            nn.init.zeros_(self.kd_residual_adapter[-1].weight)
            nn.init.zeros_(self.kd_residual_adapter[-1].bias)
        else:
            self.kd_residual_adapter = None
        raw_initial = math.log(math.expm1(initial_sigma - sigma_floor))
        if scale_mode == "heteroscedastic":
            self.shared_scale_head = nn.Linear(hidden_dim, 1)
            self.endpoint_scale_residual_head = nn.Linear(hidden_dim, endpoint_count)
            self.register_parameter("endpoint_constant_raw_scale", None)
            nn.init.zeros_(self.shared_scale_head.weight)
            nn.init.constant_(self.shared_scale_head.bias, raw_initial)
            nn.init.zeros_(self.endpoint_scale_residual_head.weight)
            nn.init.zeros_(self.endpoint_scale_residual_head.bias)
        else:
            self.shared_scale_head = None
            self.endpoint_scale_residual_head = None
            self.endpoint_constant_raw_scale = nn.Parameter(
                torch.full((endpoint_count,), raw_initial)
            )

    def scale_parameters(self) -> list[nn.Parameter]:
        """Return exactly the parameters controlling predictive scale."""
        if self.endpoint_constant_raw_scale is not None:
            return [self.endpoint_constant_raw_scale]
        assert self.shared_scale_head is not None
        assert self.endpoint_scale_residual_head is not None
        return [
            *self.shared_scale_head.parameters(),
            *self.endpoint_scale_residual_head.parameters(),
        ]

    def _raw(
        self, ordered_representation: Tensor, endpoint_index: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.trunk(ordered_representation)
        shared_mean = self.shared_regression_head(hidden).squeeze(-1)
        endpoint_mean = self.endpoint_residual_head(hidden).gather(
            1, endpoint_index[:, None]
        ).squeeze(1)
        if self.kd_residual_adapter is not None:
            kd_residual = self.kd_residual_adapter(hidden).squeeze(1)
            endpoint_mean = endpoint_mean + kd_residual * (endpoint_index == 1)
        if self.endpoint_constant_raw_scale is not None:
            raw_scale = self.endpoint_constant_raw_scale[endpoint_index]
        else:
            assert self.shared_scale_head is not None
            assert self.endpoint_scale_residual_head is not None
            scale_hidden = hidden.detach() if self.detach_scale_features else hidden
            raw_scale = self.shared_scale_head(scale_hidden).squeeze(-1)
            raw_scale = raw_scale + self.endpoint_scale_residual_head(scale_hidden).gather(
                1, endpoint_index[:, None]
            ).squeeze(1)
        return shared_mean, endpoint_mean, raw_scale

    def forward(
        self,
        representation_ab: Tensor,
        representation_ba: Tensor,
        endpoint_index: Tensor | None = None,
    ) -> MultitaskOutput:
        if endpoint_index is None:
            raise ValueError("端点感知概率头必须显式提供 endpoint_index")
        endpoint_index = endpoint_index.long()
        if endpoint_index.ndim != 1 or endpoint_index.shape[0] != representation_ab.shape[0]:
            raise ValueError("endpoint_index 必须是与 batch 等长的一维张量")
        if torch.any((endpoint_index < 0) | (endpoint_index >= self.endpoint_count)):
            raise ValueError("endpoint_index 只能为 0(Ki) 或 1(Kd)")
        shared_ab, residual_ab, scale_ab = self._raw(representation_ab, endpoint_index)
        shared_ba, residual_ba, scale_ba = self._raw(representation_ba, endpoint_index)
        shared = 0.5 * (shared_ab - shared_ba)
        residual = 0.5 * (residual_ab - residual_ba)
        mean = shared + residual
        raw_scale = 0.5 * (scale_ab + scale_ba)
        sigma = self.sigma_floor + F.softplus(raw_scale.float())
        log_variance = 2.0 * sigma.log()
        probabilities = normal_five_class_probabilities(mean, log_variance)
        return MultitaskOutput(
            regression=mean,
            logits=probabilities.log(),
            regression_shared=shared,
            regression_endpoint_residual=residual,
            log_variance=log_variance,
        )


def _endpoint_balanced_mean(
    losses: Tensor,
    endpoint_index: Tensor,
    *,
    sample_weight: Tensor | None,
    kd_weight: float,
) -> Tensor:
    if losses.ndim != 1 or endpoint_index.shape != losses.shape:
        raise ValueError("losses 和 endpoint_index 必须是等长一维张量")
    if not 0.0 < kd_weight < 1.0:
        raise ValueError("kd_weight 必须位于 (0,1)")
    if sample_weight is None:
        sample_weight = torch.ones_like(losses)
    if sample_weight.shape != losses.shape:
        raise ValueError("sample_weight 形状不一致")
    if torch.any(sample_weight <= 0) or not torch.isfinite(sample_weight).all():
        raise ValueError("sample_weight 必须为有限正数")
    endpoint_values: list[Tensor] = []
    mixture_weights: list[float] = []
    for endpoint, mixture in ((0, 1.0 - kd_weight), (1, kd_weight)):
        selected = endpoint_index == endpoint
        if not torch.any(selected):
            continue
        weights = sample_weight[selected]
        endpoint_values.append((losses[selected] * weights).sum() / weights.sum())
        mixture_weights.append(mixture)
    if not endpoint_values:
        raise ValueError("batch 中没有合法 Ki/Kd 样本")
    normalization = float(sum(mixture_weights))
    return sum(
        value * (weight / normalization)
        for value, weight in zip(endpoint_values, mixture_weights)
    )


def endpoint_balanced_huber_loss(
    prediction: Tensor,
    truth: Tensor,
    endpoint_index: Tensor,
    *,
    sample_weight: Tensor | None = None,
    kd_weight: float = 0.35,
    huber_delta: float = 0.5,
) -> Tensor:
    losses = F.huber_loss(prediction.float(), truth.float(), delta=huber_delta, reduction="none")
    return _endpoint_balanced_mean(
        losses,
        endpoint_index.long(),
        sample_weight=sample_weight,
        kd_weight=kd_weight,
    )


def endpoint_balanced_gaussian_nll_loss(
    prediction: Tensor,
    log_variance: Tensor,
    truth: Tensor,
    endpoint_index: Tensor,
    *,
    sample_weight: Tensor | None = None,
    kd_weight: float = 0.35,
    lower_bound: Tensor | None = None,
    upper_bound: Tensor | None = None,
) -> Tensor:
    """M13 端点平衡的精确/删失高斯似然。"""
    losses = gaussian_observation_nll(
        prediction,
        log_variance,
        truth,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
    return _endpoint_balanced_mean(
        losses,
        endpoint_index.long(),
        sample_weight=sample_weight,
        kd_weight=kd_weight,
    )


def endpoint_balanced_decoupled_mean_scale_loss(
    prediction: Tensor,
    log_variance: Tensor,
    truth: Tensor,
    endpoint_index: Tensor,
    *,
    sample_weight: Tensor | None = None,
    kd_weight: float = 0.35,
    huber_delta: float = 0.5,
    mean_mse_weight: float = 0.0,
    kd_huber_delta: float = 0.5,
    kd_mean_mse_weight: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Return independent mean and scale objectives for the M13 B5 ablation.

    The mean objective never depends on predictive scale.  Conversely, the scale
    objective observes a detached residual, so it cannot update the mean head or
    shared representation through the Gaussian ``1 / sigma**2`` weighting term.
    A detached scale-feature branch is still required at the model level to make
    the separation complete.
    """
    if not 0.0 <= mean_mse_weight <= 1.0:
        raise ValueError("mean_mse_weight 必须位于 [0,1]")
    if huber_delta <= 0.0 or kd_huber_delta <= 0.0:
        raise ValueError("Huber delta 必须为正数")
    if not 0.0 <= kd_mean_mse_weight <= 1.0:
        raise ValueError("kd_mean_mse_weight 必须位于 [0,1]")
    prediction32 = prediction.float()
    truth32 = truth.float()
    ki_huber = F.huber_loss(
        prediction32, truth32, delta=huber_delta, reduction="none"
    )
    kd_huber = F.huber_loss(
        prediction32, truth32, delta=kd_huber_delta, reduction="none"
    )
    is_kd = endpoint_index.long() == 1
    huber = torch.where(is_kd, kd_huber, ki_huber)
    half_squared_error = 0.5 * (prediction32 - truth32).square()
    mse_weight = torch.full_like(prediction32, mean_mse_weight)
    mse_weight = torch.where(
        is_kd,
        torch.full_like(prediction32, kd_mean_mse_weight),
        mse_weight,
    )
    mean_losses = (
        (1.0 - mse_weight) * huber
        + mse_weight * half_squared_error
    )
    mean_loss = _endpoint_balanced_mean(
        mean_losses,
        endpoint_index.long(),
        sample_weight=sample_weight,
        kd_weight=kd_weight,
    )
    scale_losses = gaussian_observation_nll(
        prediction.detach(),
        log_variance,
        truth,
    )
    scale_loss = _endpoint_balanced_mean(
        scale_losses,
        endpoint_index.long(),
        sample_weight=sample_weight,
        kd_weight=kd_weight,
    )
    return mean_loss, scale_loss


def endpoint_balanced_classification_loss(
    logits: Tensor,
    labels: Tensor,
    endpoint_index: Tensor,
    *,
    mask: Tensor | None = None,
    sample_weight: Tensor | None = None,
    endpoint_class_weights: Tensor | None = None,
    kd_weight: float = 0.5,
) -> Tensor:
    if logits.ndim != 2 or logits.shape[1] != 5:
        raise ValueError("M12 分类 logits 必须为 [N,5]")
    if mask is None:
        mask = torch.ones(len(labels), dtype=torch.bool, device=labels.device)
    if mask.shape != labels.shape or not torch.any(mask):
        raise ValueError("分类 mask 必须至少包含一个有效样本")
    selected_logits = logits[mask].float()
    selected_labels = labels[mask].long()
    selected_endpoint = endpoint_index[mask].long()
    losses = F.cross_entropy(selected_logits, selected_labels, reduction="none")
    if endpoint_class_weights is not None:
        if endpoint_class_weights.shape != (2, 5):
            raise ValueError("endpoint_class_weights 必须为 [2,5]")
        losses = losses * endpoint_class_weights[
            selected_endpoint, selected_labels
        ].to(losses)
    selected_sample_weight = sample_weight[mask] if sample_weight is not None else None
    return _endpoint_balanced_mean(
        losses,
        selected_endpoint,
        sample_weight=selected_sample_weight,
        kd_weight=kd_weight,
    )
