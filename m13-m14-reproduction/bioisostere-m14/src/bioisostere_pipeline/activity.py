from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .config import PipelineConfig


UNIT_TO_MOLAR = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
    "fm": 1e-15,
}


def normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    normalized = str(unit).strip().replace("μ", "u").replace("µ", "u").lower()
    return normalized or None


def concentration_to_molar(value: Any, unit: str | None) -> float | None:
    """Convert supported concentration units to molar; reject non-finite values."""
    normalized = normalize_unit(unit)
    if normalized not in UNIT_TO_MOLAR:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric <= 0:
        return None
    return numeric * UNIT_TO_MOLAR[normalized]


def molar_to_pactivity(value_molar: float) -> float:
    if not math.isfinite(value_molar) or value_molar <= 0:
        raise ValueError("value_molar must be finite and positive")
    return -math.log10(value_molar)


@dataclass(frozen=True)
class CuratedActivity:
    pactivity: float
    value_molar: float | None
    pactivity_source: str


@dataclass(frozen=True)
class RejectedActivity:
    reason: str


def _is_duplicate(value: Any) -> bool:
    if value is None or value == "":
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def curate_activity(
    row: Mapping[str, Any], config: PipelineConfig
) -> CuratedActivity | RejectedActivity:
    """Apply the project's exact-value, endpoint, validity and 10 µM contract."""
    endpoint = str(row.get("standard_type") or "").strip().upper()
    if endpoint not in config.supported_standard_types:
        return RejectedActivity("unsupported_standard_type")
    relation = str(row.get("standard_relation") or "").strip()
    if relation != config.required_standard_relation:
        return RejectedActivity("non_exact_relation")
    validity = row.get("data_validity_comment")
    if validity is not None and str(validity).strip():
        return RejectedActivity("data_validity_comment")
    if _is_duplicate(row.get("potential_duplicate")):
        return RejectedActivity("potential_duplicate")

    derived_molar = concentration_to_molar(
        row.get("standard_value"), row.get("standard_units")
    )
    derived_p = molar_to_pactivity(derived_molar) if derived_molar is not None else None
    supplied_p = row.get("pchembl_value")
    try:
        supplied_p = float(supplied_p) if supplied_p is not None else None
    except (TypeError, ValueError):
        supplied_p = None
    if supplied_p is not None and not math.isfinite(supplied_p):
        supplied_p = None

    if derived_p is None and supplied_p is None:
        return RejectedActivity("no_convertible_pactivity")
    if derived_p is not None and supplied_p is not None and abs(derived_p - supplied_p) > 0.11:
        return RejectedActivity("pchembl_unit_mismatch")

    if derived_molar is not None:
        if derived_molar > config.max_activity_molar:
            return RejectedActivity("above_10uM")
        pactivity = derived_p
        source = "standard_value"
    else:
        if supplied_p < config.min_pactivity:
            return RejectedActivity("above_10uM")
        pactivity = supplied_p
        source = "pchembl_value"

    if pactivity < config.min_pactivity - 1e-12:
        return RejectedActivity("below_min_pactivity")
    return CuratedActivity(float(pactivity), derived_molar, source)


def median_absolute_deviation(values: Iterable[float]) -> float:
    data = [float(x) for x in values]
    if not data:
        raise ValueError("MAD requires at least one value")
    center = statistics.median(data)
    return float(statistics.median(abs(x - center) for x in data))


def summarize_replicates(values: Iterable[float]) -> dict[str, float | int]:
    data = [float(x) for x in values]
    if not data:
        raise ValueError("replicate summary requires at least one value")
    return {
        "n_measurements": len(data),
        "pactivity_median": float(statistics.median(data)),
        "pactivity_mad": median_absolute_deviation(data),
        "pactivity_min": min(data),
        "pactivity_max": max(data),
    }


def percentile(values: Iterable[float], fraction: float) -> float:
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("percentile requires data")
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0,1]")
    position = (len(data) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    return data[lower] + (data[upper] - data[lower]) * (position - lower)


def summarize_assays(values: Iterable[float]) -> dict[str, float | int]:
    data = [float(x) for x in values]
    if not data:
        raise ValueError("assay summary requires at least one value")
    return {
        "n_assays": len(data),
        "pactivity_median": float(statistics.median(data)),
        "pactivity_iqr": percentile(data, 0.75) - percentile(data, 0.25),
        "pactivity_min": min(data),
        "pactivity_max": max(data),
    }

