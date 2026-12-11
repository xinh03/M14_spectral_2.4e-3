"""Shared five-class activity-change contract for models and rule statistics."""

from __future__ import annotations

from typing import Any, Mapping


FIVE_CLASS_BOUNDARIES = (-1.0, -0.3, 0.3, 1.0)
FIVE_CLASS_NAMES = (
    "strong_decrease",
    "moderate_decrease",
    "conserved",
    "moderate_increase",
    "strong_increase",
)
FIVE_CLASS_LABELS_ZH = {
    "strong_decrease": "显著降低（Δ < -1）",
    "moderate_decrease": "中度降低（-1 ≤ Δ < -0.3）",
    "conserved": "基本保持（-0.3 ≤ Δ ≤ 0.3）",
    "moderate_increase": "中度提高（0.3 < Δ ≤ 1）",
    "strong_increase": "显著提高（Δ > 1）",
}
FIVE_CLASS_SHORT_LABELS_ZH = {
    "strong_decrease": "显著降低",
    "moderate_decrease": "中度降低",
    "conserved": "基本保持",
    "moderate_increase": "中度提高",
    "strong_increase": "显著提高",
}
FIVE_CLASS_BINS = (
    ("strong_decrease", None, -1.0),
    ("moderate_decrease", -1.0, -0.3),
    ("conserved", -0.3, 0.3),
    ("moderate_increase", 0.3, 1.0),
    ("strong_increase", 1.0, None),
)
FIVE_CLASS_SQL_SELECT = """
    SUM(delta_pactivity < -1.0) AS strong_decrease_count,
    SUM(delta_pactivity >= -1.0 AND delta_pactivity < -0.3) AS moderate_decrease_count,
    SUM(delta_pactivity >= -0.3 AND delta_pactivity <= 0.3) AS conserved_count,
    SUM(delta_pactivity > 0.3 AND delta_pactivity <= 1.0) AS moderate_increase_count,
    SUM(delta_pactivity > 1.0) AS strong_increase_count
""".strip()


def five_class_name(delta: float) -> str:
    value = float(delta)
    if value < -1.0:
        return "strong_decrease"
    if value < -0.3:
        return "moderate_decrease"
    if value <= 0.3:
        return "conserved"
    if value <= 1.0:
        return "moderate_increase"
    return "strong_increase"


def attach_five_class_statistics(item: dict[str, Any]) -> dict[str, Any]:
    pair_count = int(item.get("pair_count") or 0)
    counts = {
        name: int(item.get(f"{name}_count") or 0)
        for name in FIVE_CLASS_NAMES
    }
    fractions = {
        name: count / pair_count if pair_count else 0.0
        for name, count in counts.items()
    }
    for name in FIVE_CLASS_NAMES:
        item[f"{name}_count"] = counts[name]
        item[f"{name}_fraction"] = fractions[name]
    item["five_class_counts"] = counts
    item["five_class_fractions"] = fractions
    item["five_class_labels_zh"] = dict(FIVE_CLASS_LABELS_ZH)
    item["five_class_boundaries"] = list(FIVE_CLASS_BOUNDARIES)
    item["dominant_five_class"] = max(counts, key=counts.get) if pair_count else None
    item["affinity_change_bins"] = [
        {
            "class_name": name,
            "label": FIVE_CLASS_LABELS_ZH[name],
            "lower": lower,
            "upper": upper,
            "count": counts[name],
            "fraction": fractions[name],
        }
        for name, lower, upper in FIVE_CLASS_BINS
    ]
    return item


def reverse_five_class_statistics(item: dict[str, Any]) -> dict[str, Any]:
    old = {
        name: int(item.get(f"{name}_count") or 0)
        for name in FIVE_CLASS_NAMES
    }
    for source, destination in zip(FIVE_CLASS_NAMES, reversed(FIVE_CLASS_NAMES), strict=True):
        item[f"{source}_count"] = old[destination]
    return attach_five_class_statistics(item)


def five_class_payload(values: Mapping[str, float]) -> dict[str, Any]:
    probabilities = {name: float(values[name]) for name in FIVE_CLASS_NAMES}
    return {
        "five_class_probabilities": probabilities,
        "five_class_labels_zh": dict(FIVE_CLASS_LABELS_ZH),
        "five_class_boundaries": list(FIVE_CLASS_BOUNDARIES),
    }
