from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)


CLASS_NAMES = ("decreased", "conserved", "increased")


def _calibration_errors(
    truth: np.ndarray,
    probability: np.ndarray,
    ece_bins: int,
) -> tuple[float, list[dict[str, float | int]], float, float]:
    prediction = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    correctness = prediction == truth
    edges = np.linspace(0.0, 1.0, ece_bins + 1)
    ece = 0.0
    bin_rows: list[dict[str, float | int]] = []
    for bin_index in range(ece_bins):
        lower, upper = edges[bin_index], edges[bin_index + 1]
        selected = (confidence >= lower) & (
            confidence <= upper if bin_index == ece_bins - 1 else confidence < upper
        )
        count = int(selected.sum())
        if not count:
            continue
        mean_confidence = float(confidence[selected].mean())
        accuracy = float(correctness[selected].mean())
        gap = abs(accuracy - mean_confidence)
        ece += count / len(truth) * gap
        bin_rows.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "absolute_gap": gap,
            }
        )
    one_hot = np.eye(probability.shape[1], dtype=np.float64)[truth]
    clipped = np.clip(probability[np.arange(len(truth)), truth], 1e-15, 1.0)
    brier = float(np.mean(np.sum((probability - one_hot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(clipped)))
    return float(ece), bin_rows, brier, nll


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 1:
        raise ValueError("回归真值和预测必须是相同长度的一维数组")
    if not (np.isfinite(truth).all() and np.isfinite(prediction).all()):
        raise ValueError("回归指标不接受 NaN/Inf")
    correlation = spearmanr(truth, prediction).statistic if len(truth) >= 2 else np.nan
    return {
        "r2": float(r2_score(truth, prediction)) if len(truth) >= 2 else float("nan"),
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "spearman": float(correlation),
        "median_absolute_error": float(np.median(np.abs(truth - prediction))),
    }


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    if truth.shape != prediction.shape or truth.ndim != 1:
        raise ValueError("分类真值和预测必须是相同长度的一维数组")
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=labels, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(class_names)
    }
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(truth, prediction, labels=labels, average="micro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                truth, prediction, labels=labels, average="weighted", zero_division=0
            )
        ),
        # 等价于 sklearn 对真值中实际出现类别的平均 recall，但不会在
        # 单类 bootstrap 重采样中产生误导性的 warning。
        "balanced_accuracy": float(
            np.mean(recall[np.asarray(support) > 0])
            if np.any(np.asarray(support) > 0)
            else 0.0
        ),
        "mcc": float(matthews_corrcoef(truth, prediction))
        if len(np.unique(np.concatenate([truth, prediction]))) > 1
        else 0.0,
        "per_class": per_class,
        "per_class_recall": {name: values["recall"] for name, values in per_class.items()},
        "confusion_matrix": confusion_matrix(truth, prediction, labels=labels).tolist(),
    }


def ordinal_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """普通多分类指标外，增加对类别距离敏感的 M12 有序指标。"""
    result = classification_metrics(y_true, y_pred, class_names=class_names)
    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    if len(truth) == 0:
        raise ValueError("有序分类指标至少需要一个样本")
    distance = np.abs(truth - prediction)
    result.update(
        {
            "ordinal_mae": float(distance.mean()),
            "within_one_class_accuracy": float(np.mean(distance <= 1)),
            "quadratic_weighted_kappa": float(
                cohen_kappa_score(
                    truth,
                    prediction,
                    labels=np.arange(len(class_names)),
                    weights="quadratic",
                )
            )
            if len(np.unique(np.concatenate([truth, prediction]))) > 1
            else 0.0,
        }
    )
    return result


def probabilistic_classification_metrics(
    y_true: Sequence[int],
    probabilities: np.ndarray,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """多分类概率评价；测试切片缺类时返回 None 而不是伪造 AUROC。"""
    truth = np.asarray(y_true, dtype=np.int64)
    if ece_bins <= 0:
        raise ValueError("ECE bin 数必须为正整数")
    probability = np.asarray(probabilities, dtype=np.float64)
    class_count = len(class_names)
    if probability.shape != (len(truth), class_count):
        raise ValueError("概率矩阵形状必须为 [样本数, 类别数]")
    if len(truth) == 0:
        raise ValueError("概率指标至少需要一个样本")
    if not np.isfinite(probability).all() or np.any(probability < 0):
        raise ValueError("分类概率必须为有限非负数")
    row_sum = probability.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0):
        raise ValueError("每行分类概率之和必须为正数")
    probability = probability / row_sum
    if np.any((truth < 0) | (truth >= class_count)):
        raise ValueError("分类真值超出概率矩阵类别范围")

    auroc: dict[str, float | None] = {}
    auprc: dict[str, float | None] = {}
    undefined: dict[str, str] = {}
    for index, name in enumerate(class_names):
        binary_truth = truth == index
        positive_count = int(binary_truth.sum())
        if positive_count == 0 or positive_count == len(truth):
            auroc[name] = None
            auprc[name] = None
            undefined[name] = (
                "该切片没有正类样本" if positive_count == 0 else "该切片没有负类样本"
            )
            continue
        auroc[name] = float(roc_auc_score(binary_truth, probability[:, index]))
        auprc[name] = float(average_precision_score(binary_truth, probability[:, index]))

    ece, bin_rows, brier, nll = _calibration_errors(truth, probability, ece_bins)
    available_auroc = [value for value in auroc.values() if value is not None]
    available_auprc = [value for value in auprc.values() if value is not None]
    return {
        "ovr_auroc_per_class": auroc,
        "ovr_auroc_macro_available_classes": float(np.mean(available_auroc))
        if available_auroc
        else None,
        "ovr_auprc_per_class": auprc,
        "ovr_auprc_macro_available_classes": float(np.mean(available_auprc))
        if available_auprc
        else None,
        "undefined_probability_metrics": undefined,
        "ece": float(ece),
        "ece_bins": bin_rows,
        "brier_multiclass": brier,
        "negative_log_likelihood": nll,
    }


def prediction_distribution(
    regression_prediction: Sequence[float],
    probabilities: np.ndarray,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    regression = np.asarray(regression_prediction, dtype=np.float64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if regression.ndim != 1 or probability.shape != (len(regression), len(class_names)):
        raise ValueError("预测分布输入形状不一致")
    probability = probability / probability.sum(axis=1, keepdims=True)
    predicted_class = probability.argmax(axis=1)
    quantiles = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    return {
        "sample_count": len(regression),
        "regression": {
            "mean": float(regression.mean()),
            "standard_deviation": float(regression.std()),
            "minimum": float(regression.min()),
            "maximum": float(regression.max()),
            "quantiles": {
                str(value): float(np.quantile(regression, value)) for value in quantiles
            },
        },
        "mean_class_probability": {
            name: float(probability[:, index].mean())
            for index, name in enumerate(class_names)
        },
        "predicted_class_fraction": {
            name: float(np.mean(predicted_class == index))
            for index, name in enumerate(class_names)
        },
        "confidence": {
            "mean": float(probability.max(axis=1).mean()),
            "median": float(np.median(probability.max(axis=1))),
        },
    }


def bootstrap_confidence_intervals(
    regression_truth: Sequence[float],
    regression_prediction: Sequence[float],
    class_truth: Sequence[int],
    probabilities: np.ndarray,
    *,
    resamples: int,
    confidence_level: float = 0.95,
    seed: int = 20260731,
    groups: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """可扩展 row/group bootstrap；groups 存在时整组抽样防止伪重复。"""
    if resamples <= 0:
        raise ValueError("bootstrap resamples 必须为正整数")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence level 必须位于 (0, 1)")
    y_reg = np.asarray(regression_truth, dtype=np.float64)
    p_reg = np.asarray(regression_prediction, dtype=np.float64)
    y_cls = np.asarray(class_truth, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if not (len(y_reg) == len(p_reg) == len(y_cls) == len(probability)):
        raise ValueError("bootstrap 输入长度不一致")
    if groups is None:
        units = None
        unit_count = len(y_reg)
        unit_kind = "row"
    else:
        group_values = np.asarray(groups)
        if len(group_values) != len(y_reg):
            raise ValueError("bootstrap groups 长度不一致")
        _, inverse = np.unique(group_values, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        boundaries = np.cumsum(np.bincount(inverse))[:-1]
        units = [indices for indices in np.split(order, boundaries) if len(indices)]
        unit_count = len(units)
        unit_kind = "group"
    generator = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "r2": [],
        "mae": [],
        "rmse": [],
        "accuracy": [],
        "macro_f1": [],
        "balanced_accuracy": [],
        "mcc": [],
        "ece": [],
        "brier_multiclass": [],
        "negative_log_likelihood": [],
    }
    for _ in range(resamples):
        if units is None:
            # 一个 int64 index 数组即可，避免为百万行创建百万个小 ndarray。
            indices = generator.integers(0, len(y_reg), size=len(y_reg))
        else:
            selected_units = generator.integers(0, len(units), size=len(units))
            indices = np.concatenate([units[index] for index in selected_units])
        selected_truth = y_reg[indices]
        selected_prediction = p_reg[indices]
        residual = selected_prediction - selected_truth
        denominator = np.sum((selected_truth - selected_truth.mean()) ** 2)
        reg = {
            "r2": float(1.0 - np.sum(residual**2) / denominator)
            if denominator > 0
            else float("nan"),
            "mae": float(np.mean(np.abs(residual))),
            "rmse": float(np.sqrt(np.mean(residual**2))),
        }
        predicted = probability[indices].argmax(axis=1)
        cls = classification_metrics(y_cls[indices], predicted)
        selected_probability = probability[indices]
        normalized_probability = selected_probability / selected_probability.sum(
            axis=1, keepdims=True
        )
        ece, _, brier, nll = _calibration_errors(
            y_cls[indices], normalized_probability, 15
        )
        prob = {
            "ece": ece,
            "brier_multiclass": brier,
            "negative_log_likelihood": nll,
        }
        for name in ("r2", "mae", "rmse"):
            if np.isfinite(reg[name]):
                values[name].append(float(reg[name]))
        for name in ("accuracy", "macro_f1", "balanced_accuracy", "mcc"):
            values[name].append(float(cls[name]))
        for name in ("ece", "brier_multiclass", "negative_log_likelihood"):
            values[name].append(float(prob[name]))
    alpha = (1.0 - confidence_level) / 2.0
    intervals = {
        name: {
            "lower": float(np.quantile(metric_values, alpha)) if metric_values else None,
            "upper": float(np.quantile(metric_values, 1.0 - alpha)) if metric_values else None,
            "valid_resamples": len(metric_values),
        }
        for name, metric_values in values.items()
    }
    return {
        "method": "nonparametric_percentile_bootstrap",
        "sampling_unit": unit_kind,
        "resamples": resamples,
        "confidence_level": confidence_level,
        "seed": seed,
        "unit_count": unit_count,
        "intervals": intervals,
    }


def antisymmetry_metrics(
    forward_regression: Sequence[float],
    reverse_regression: Sequence[float],
    forward_probabilities: np.ndarray,
    reverse_probabilities: np.ndarray,
    *,
    class_swap_permutation: Sequence[int] | None = None,
) -> dict[str, float]:
    forward_reg = np.asarray(forward_regression, dtype=np.float64)
    reverse_reg = np.asarray(reverse_regression, dtype=np.float64)
    forward_prob = np.asarray(forward_probabilities, dtype=np.float64)
    reverse_prob = np.asarray(reverse_probabilities, dtype=np.float64)
    if forward_reg.shape != reverse_reg.shape:
        raise ValueError("正反向回归预测形状不一致")
    if forward_prob.shape != reverse_prob.shape or forward_prob.ndim != 2:
        raise ValueError("正反向分类概率形状不一致")
    if class_swap_permutation is None:
        if forward_prob.shape[1] == 3:
            class_swap_permutation = (2, 1, 0)
        elif forward_prob.shape[1] == 4:
            class_swap_permutation = (3, 2, 1, 0)
        elif forward_prob.shape[1] == 5:
            class_swap_permutation = (4, 3, 2, 1, 0)
        else:
            raise ValueError("未知类别数必须显式提供 class_swap_permutation")
    if sorted(class_swap_permutation) != list(range(forward_prob.shape[1])):
        raise ValueError("class_swap_permutation 与概率列不匹配")
    swapped_reverse = reverse_prob[:, list(class_swap_permutation)]
    return {
        "mean_absolute_regression_antisymmetry_error": float(
            np.mean(np.abs(forward_reg + reverse_reg))
        ),
        "maximum_absolute_regression_antisymmetry_error": float(
            np.max(np.abs(forward_reg + reverse_reg))
        ),
        "mean_probability_swap_error": float(np.mean(np.abs(forward_prob - swapped_reverse))),
        "maximum_probability_swap_error": float(np.max(np.abs(forward_prob - swapped_reverse))),
    }


def validation_composite(metrics: dict[str, Any]) -> float:
    regression = metrics["regression"]
    classification = metrics["classification"]
    return float(
        0.40 * regression["r2"]
        + 0.25 * classification["macro_f1"]
        + 0.20 * classification["mcc"]
        + 0.15 * classification["balanced_accuracy"]
    )
