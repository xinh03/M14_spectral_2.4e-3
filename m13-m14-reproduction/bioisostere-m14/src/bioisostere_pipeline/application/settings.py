from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ServiceSettings:
    schema_version: str
    data_version: str
    workspace_database: Path
    service_index: Path
    max_input_length: int
    max_structure_length: int
    max_sites: int
    max_context_candidates: int
    default_result_limit: int
    max_result_limit: int
    improving_delta: float
    conserving_delta: float
    public_pair_count: int
    public_assay_count: int
    public_target_count: int
    public_context_count: int
    raw_database: Path | None = None
    local_environment_index: Path | None = None
    activity_change_model_enabled: bool = False
    activity_change_release_mode: str = "historical_only"
    activity_change_release_manifest: Path | None = None
    activity_change_max_sequence_length: int = 20000
    activity_change_m11_checkpoint: Path | None = None
    activity_change_graphmvp_checkpoint: Path | None = None
    activity_change_graph_cache: Path | None = None
    activity_change_esm_cache: Path | None = None
    activity_change_target_sequences: Path | None = None
    activity_change_train_data: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ServiceSettings":
        config_path = Path(path) if path else PROJECT_ROOT / "configs/application/service.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        for key in (
            "workspace_database",
            "service_index",
            "raw_database",
            "local_environment_index",
            "activity_change_release_manifest",
            "activity_change_m11_checkpoint",
            "activity_change_graphmvp_checkpoint",
            "activity_change_graph_cache",
            "activity_change_esm_cache",
            "activity_change_target_sequences",
            "activity_change_train_data",
        ):
            if payload.get(key):
                candidate = Path(payload[key])
                payload[key] = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
        environment_manifest = os.environ.get("BIOISOSTERE_ACTIVITY_MODEL_MANIFEST")
        if environment_manifest:
            payload["activity_change_release_manifest"] = Path(environment_manifest).resolve()
            if "activity_change_release_mode" not in payload:
                payload["activity_change_release_mode"] = "research_preview"
        environment_enabled = os.environ.get("BIOISOSTERE_ACTIVITY_MODEL_ENABLED")
        if environment_enabled is not None:
            payload["activity_change_model_enabled"] = environment_enabled.strip().lower() in {
                "1", "true", "yes", "on"
            }
        environment_mode = os.environ.get("BIOISOSTERE_ACTIVITY_MODEL_MODE")
        if environment_mode:
            payload["activity_change_release_mode"] = environment_mode
        mode = str(payload.get("activity_change_release_mode", "historical_only")).strip().lower()
        if mode not in {"historical_only", "research_preview", "released"}:
            mode = "historical_only"
        payload["activity_change_release_mode"] = mode
        # A safe default: historical_only implies the model feature is off
        # unless an explicit manifest path is provided.
        if mode == "historical_only" and not payload.get("activity_change_release_manifest"):
            payload["activity_change_model_enabled"] = False
        return cls(**payload)


def load_safety_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else PROJECT_ROOT / "configs/application/safety_targets.json"
    return json.loads(config_path.read_text(encoding="utf-8"))
