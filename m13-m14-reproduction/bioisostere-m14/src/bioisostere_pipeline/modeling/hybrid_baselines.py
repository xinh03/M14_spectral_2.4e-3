from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .metrics import classification_metrics, regression_metrics


CLASS_ORDER = ("decreased", "conserved", "increased")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_ORDER)}
_REVERSED_CLASS_INDEX = np.asarray((2, 1, 0), dtype=np.int64)
LOOKUP_KINDS = (
    "undirected_compound_pair",
    "undirected_replacement",
    "context_replacement",
)


@dataclass(frozen=True)
class LookupPrediction:
    """One lookup result in the orientation of the query row."""

    count: int
    delta: float
    probabilities: np.ndarray

    @property
    def covered(self) -> bool:
        return self.count > 0


@dataclass(frozen=True)
class GlobalPrior:
    count: int
    delta: float
    probabilities: np.ndarray


def _orientation(left: str, right: str) -> int:
    return 1 if left <= right else -1


def canonical_lookup_key(row: Mapping[str, Any], kind: str) -> tuple[Any, int]:
    """Return direction-invariant key and sign from row to canonical direction."""
    if kind == "undirected_compound_pair":
        return str(row["undirected_compound_pair_key"]), _orientation(
            str(row["source_molecule_id"]), str(row["destination_molecule_id"])
        )
    if kind == "undirected_replacement":
        return str(row["undirected_replacement"]), _orientation(
            str(row["source_fragment"]), str(row["destination_fragment"])
        )
    if kind == "context_replacement":
        return (
            str(row["context_smiles"]),
            str(row["undirected_replacement"]),
        ), _orientation(str(row["source_fragment"]), str(row["destination_fragment"]))
    raise ValueError(f"未知 lookup 类型：{kind}")


def required_columns(kind: str) -> tuple[str, ...]:
    if kind == "undirected_compound_pair":
        return (
            "undirected_compound_pair_key",
            "source_molecule_id",
            "destination_molecule_id",
        )
    if kind == "undirected_replacement":
        return (
            "undirected_replacement",
            "source_fragment",
            "destination_fragment",
        )
    if kind == "context_replacement":
        return (
            "context_smiles",
            "undirected_replacement",
            "source_fragment",
            "destination_fragment",
        )
    raise ValueError(f"未知 lookup 类型：{kind}")


class TrainOnlyLookup:
    """Streaming sufficient-statistic lookup fitted from training rows only.

    Values are mutable compact lists ``[n, sum_delta, c0, c1, c2]``.  The
    estimator deliberately has no method accepting a validation label.
    """

    def __init__(self, kind: str):
        if kind not in LOOKUP_KINDS:
            raise ValueError(f"未知 lookup 类型：{kind}")
        self.kind = kind
        self.statistics: dict[Any, list[float | int]] = {}
        self.rows_seen = 0

    def update(self, row: Mapping[str, Any]) -> None:
        key, sign = canonical_lookup_key(row, self.kind)
        delta = float(row["delta_pactivity"]) * sign
        class_index = CLASS_TO_INDEX[str(row["model_activity_class"])]
        if sign < 0:
            class_index = int(_REVERSED_CLASS_INDEX[class_index])
        values = self.statistics.get(key)
        if values is None:
            values = [0, 0.0, 0, 0, 0]
            self.statistics[key] = values
        values[0] += 1
        values[1] += delta
        values[2 + class_index] += 1
        self.rows_seen += 1

    def fit(self, rows: Iterable[Mapping[str, Any]]) -> "TrainOnlyLookup":
        for row in rows:
            self.update(row)
        return self

    def predict(self, row: Mapping[str, Any]) -> LookupPrediction | None:
        key, sign = canonical_lookup_key(row, self.kind)
        values = self.statistics.get(key)
        if values is None:
            return None
        count = int(values[0])
        delta = float(values[1]) / count
        probabilities = np.asarray(values[2:5], dtype=np.float64) / count
        if sign < 0:
            delta = -delta
            probabilities = probabilities[_REVERSED_CLASS_INDEX]
        return LookupPrediction(count=count, delta=delta, probabilities=probabilities)


def fit_global_prior(rows: Iterable[Mapping[str, Any]]) -> GlobalPrior:
    count = 0
    delta_sum = 0.0
    classes = np.zeros(3, dtype=np.int64)
    for row in rows:
        count += 1
        delta_sum += float(row["delta_pactivity"])
        classes[CLASS_TO_INDEX[str(row["model_activity_class"])]] += 1
    if count == 0:
        raise ValueError("训练集为空，无法拟合全局先验")
    return GlobalPrior(
        count=count,
        delta=delta_sum / count,
        probabilities=classes.astype(np.float64) / count,
    )


def shrink_prediction(
    child: LookupPrediction | None,
    parent_delta: float,
    parent_probabilities: np.ndarray,
    *,
    strength: float,
) -> LookupPrediction:
    if strength <= 0:
        raise ValueError("shrinkage strength 必须为正数")
    if child is None:
        return LookupPrediction(0, float(parent_delta), np.asarray(parent_probabilities))
    denominator = child.count + strength
    return LookupPrediction(
        child.count,
        (child.count * child.delta + strength * parent_delta) / denominator,
        (
            child.count * child.probabilities
            + strength * np.asarray(parent_probabilities, dtype=np.float64)
        )
        / denominator,
    )


def hierarchical_fallback(
    *,
    compound_pair: LookupPrediction | None,
    replacement: LookupPrediction | None,
    context_replacement: LookupPrediction | None,
    global_prior: GlobalPrior,
    replacement_strength: float = 20.0,
    context_strength: float = 10.0,
    compound_strength: float = 20.0,
) -> LookupPrediction:
    """Shrink context→replacement→global and blend with compound-pair lookup."""
    replacement_path = shrink_prediction(
        replacement,
        global_prior.delta,
        global_prior.probabilities,
        strength=replacement_strength,
    )
    context_path = shrink_prediction(
        context_replacement,
        replacement_path.delta,
        replacement_path.probabilities,
        strength=context_strength,
    )
    compound_path = shrink_prediction(
        compound_pair,
        global_prior.delta,
        global_prior.probabilities,
        strength=compound_strength,
    )
    context_weight = (
        context_replacement.count / (context_replacement.count + context_strength)
        if context_replacement is not None
        else replacement.count / (replacement.count + replacement_strength)
        if replacement is not None
        else 0.0
    )
    compound_weight = (
        compound_pair.count / (compound_pair.count + compound_strength)
        if compound_pair is not None
        else 0.0
    )
    total_weight = context_weight + compound_weight
    if total_weight == 0:
        return LookupPrediction(0, global_prior.delta, global_prior.probabilities.copy())
    delta = (
        context_weight * context_path.delta + compound_weight * compound_path.delta
    ) / total_weight
    probabilities = (
        context_weight * context_path.probabilities
        + compound_weight * compound_path.probabilities
    ) / total_weight
    evidence_count = max(
        context_replacement.count if context_replacement is not None else 0,
        replacement.count if replacement is not None else 0,
        compound_pair.count if compound_pair is not None else 0,
    )
    return LookupPrediction(evidence_count, float(delta), probabilities)


def evaluate_baseline(
    truth_delta: Sequence[float],
    truth_class: Sequence[int],
    prediction_delta: Sequence[float],
    prediction_probabilities: np.ndarray,
    covered: Sequence[bool],
) -> dict[str, Any]:
    truth_delta_array = np.asarray(truth_delta, dtype=np.float64)
    truth_class_array = np.asarray(truth_class, dtype=np.int64)
    prediction_delta_array = np.asarray(prediction_delta, dtype=np.float64)
    probabilities = np.asarray(prediction_probabilities, dtype=np.float64)
    covered_array = np.asarray(covered, dtype=bool)
    if not (
        len(truth_delta_array)
        == len(truth_class_array)
        == len(prediction_delta_array)
        == len(probabilities)
        == len(covered_array)
    ):
        raise ValueError("指标输入长度不一致")
    predicted_class = probabilities.argmax(axis=1)

    def metrics(mask: np.ndarray) -> dict[str, Any] | None:
        if not mask.any():
            return None
        return {
            "rows": int(mask.sum()),
            "regression": regression_metrics(
                truth_delta_array[mask], prediction_delta_array[mask]
            ),
            "classification": classification_metrics(
                truth_class_array[mask], predicted_class[mask]
            ),
        }

    all_rows = np.ones(len(truth_delta_array), dtype=bool)
    return {
        "rows": len(truth_delta_array),
        "covered_rows": int(covered_array.sum()),
        "coverage": float(covered_array.mean()) if len(covered_array) else 0.0,
        "overall": metrics(all_rows),
        "covered_only": metrics(covered_array),
    }
