from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    schema_version: str = "1.0.0"
    chembl_release: int = 37
    max_activity_molar: float = 1e-5
    min_pactivity: float = 5.0
    supported_standard_types: tuple[str, ...] = (
        "IC50", "EC50", "KI", "KD", "AC50", "XC50", "POTENCY"
    )
    required_standard_relation: str = "="
    max_molecular_weight: float = 800.0
    min_assay_confidence_score: int = 7
    max_cuts: int = 3
    max_cut_bonds: int = 20
    max_variable_heavy_atoms: int = 12
    max_variable_fraction: float = 0.5
    activity_conserving_delta: float = 1.0
    target_heterogeneity_iqr_warning: float = 1.0
    batch_size: int = 50_000
    fragment_commit_interval: int = 10_000
    fragment_workers: int = 1
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "PipelineConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in cls.__dataclass_fields__.values() if f.name != "extra"}
        values = {k: v for k, v in raw.items() if k in known}
        if "supported_standard_types" in values:
            values["supported_standard_types"] = tuple(
                str(x).upper() for x in values["supported_standard_types"]
            )
        values["extra"] = {k: v for k, v in raw.items() if k not in known}
        cfg = cls(**values)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.max_activity_molar <= 0:
            raise ValueError("max_activity_molar must be positive")
        if self.min_pactivity < 0:
            raise ValueError("min_pactivity must be non-negative")
        if not 1 <= self.max_cuts <= 3:
            raise ValueError("max_cuts must be between 1 and 3")
        if not 0 < self.max_variable_fraction < 1:
            raise ValueError("max_variable_fraction must be in (0, 1)")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.fragment_workers < 1:
            raise ValueError("fragment_workers must be positive")
