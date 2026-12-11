from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class CandidatePair:
    pair_id: str
    layer: str
    source_molecule_id: str
    destination_molecule_id: str
    source_fragment: str
    destination_fragment: str
    replacement: str
    delta_pactivity: float
    fold_change: float
    activity_class: str
    evidence_tier: str


def classify_delta(delta_pactivity: float, conserving_limit: float = 1.0) -> str:
    if abs(delta_pactivity) <= conserving_limit:
        return "activity-conserving"
    if delta_pactivity > conserving_limit:
        return "potency-improving"
    return "potency-reducing"


def evidence_tier(
    layer: str,
    *,
    source_n: int = 1,
    destination_n: int = 1,
    heterogeneity_iqr: float | None = None,
    heterogeneity_warning: float = 1.0,
) -> str:
    if layer == "assay":
        return "A" if source_n > 1 and destination_n > 1 else "B"
    if layer == "target":
        if heterogeneity_iqr is not None and heterogeneity_iqr > heterogeneity_warning:
            return "D"
        return "C"
    return "D"


def build_candidate_pair(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    layer: str,
    group_key: str,
    context_smiles: str,
    conserving_limit: float = 1.0,
    heterogeneity_warning: float = 1.0,
) -> CandidatePair:
    """Orient a transformation lexically, then compute destination minus source potency."""
    if layer not in {"assay", "target"}:
        raise ValueError("layer must be assay or target")
    if left["variable_smiles"] == right["variable_smiles"]:
        raise ValueError("a replacement requires different variable fragments")
    ordered = sorted(
        (left, right),
        key=lambda row: (str(row["variable_smiles"]), str(row["molecule_id"])),
    )
    source, destination = ordered
    delta = float(destination["pactivity_median"]) - float(source["pactivity_median"])
    replacement = f"{source['variable_smiles']}>>{destination['variable_smiles']}"
    identity = "\x1f".join(
        (
            layer,
            group_key,
            context_smiles,
            str(source["molecule_id"]),
            str(destination["molecule_id"]),
            replacement,
        )
    )
    pair_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    source_n = int(source.get("n_measurements", source.get("n_assays", 1)))
    destination_n = int(destination.get("n_measurements", destination.get("n_assays", 1)))
    heterogeneity = max(
        float(source.get("pactivity_iqr", 0.0) or 0.0),
        float(destination.get("pactivity_iqr", 0.0) or 0.0),
    )
    return CandidatePair(
        pair_id=pair_id,
        layer=layer,
        source_molecule_id=str(source["molecule_id"]),
        destination_molecule_id=str(destination["molecule_id"]),
        source_fragment=str(source["variable_smiles"]),
        destination_fragment=str(destination["variable_smiles"]),
        replacement=replacement,
        delta_pactivity=delta,
        fold_change=10.0**delta,
        activity_class=classify_delta(delta, conserving_limit),
        evidence_tier=evidence_tier(
            layer,
            source_n=source_n,
            destination_n=destination_n,
            heterogeneity_iqr=heterogeneity if layer == "target" else None,
            heterogeneity_warning=heterogeneity_warning,
        ),
    )

