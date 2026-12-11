#!/usr/bin/env python3
"""审计 M7 正式权重并输出可机读 JSON，不读取任何评价标签。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping

import torch
from safetensors import safe_open
from transformers import EsmModel

from bioisostere_pipeline.modeling.graphmvp_adapter import GraphMVPGIN


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (20260821, 20260822, 20260823)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_summary(mapping: Mapping[str, torch.Tensor]) -> dict[str, object]:
    tensors = {name: value for name, value in mapping.items() if torch.is_tensor(value)}
    return {
        "tensor_count": len(tensors),
        "element_count": sum(value.numel() for value in tensors.values()),
        "raw_tensor_bytes": sum(value.numel() * value.element_size() for value in tensors.values()),
        "dtype_tensor_counts": dict(Counter(str(value.dtype) for value in tensors.values())),
    }


def audit_graphmvp(path: Path) -> dict[str, object]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise TypeError("GraphMVP checkpoint 顶层不是 state_dict")
    model = GraphMVPGIN()
    model.load_state_dict(state, strict=True)
    return {
        "role": "frozen_external_encoder",
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "file_size_bytes": path.stat().st_size,
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "state_including_buffers": tensor_summary(model.state_dict()),
        "strict_load_coverage": 1.0,
        "included_in_m7_best_pt": False,
    }


def audit_esm2(directory: Path) -> dict[str, object]:
    path = directory / "model.safetensors"
    with safe_open(path, framework="pt", device="cpu") as handle:
        state = {name: handle.get_tensor(name) for name in handle.keys()}
    model = EsmModel.from_pretrained(directory, local_files_only=True)
    parameter_count = sum(value.numel() for value in model.parameters())
    serialized = tensor_summary(state)
    non_parameter_elements = int(serialized["element_count"]) - parameter_count
    return {
        "role": "frozen_external_encoder",
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "file_size_bytes": path.stat().st_size,
        "parameter_count": parameter_count,
        "serialized_state": serialized,
        "serialized_non_parameter_buffer_elements": non_parameter_elements,
        "architecture": {
            "layers": model.config.num_hidden_layers,
            "hidden_size": model.config.hidden_size,
            "attention_heads": model.config.num_attention_heads,
        },
        "included_in_m7_best_pt": False,
    }


def audit_m7_checkpoint(path: Path, seed: int) -> dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_state = checkpoint["model"]
    components: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tensor_count": 0, "element_count": 0, "raw_tensor_bytes": 0}
    )
    for name, value in model_state.items():
        component = name.split(".", 1)[0]
        components[component]["tensor_count"] += 1
        components[component]["element_count"] += value.numel()
        components[component]["raw_tensor_bytes"] += value.numel() * value.element_size()

    optimizer_tensors = []
    for parameter_state in checkpoint["optimizer"]["state"].values():
        optimizer_tensors.extend(value for value in parameter_state.values() if torch.is_tensor(value))
    optimizer_summary = tensor_summary({str(index): value for index, value in enumerate(optimizer_tensors)})
    model_summary = tensor_summary(model_state)
    accounted = int(model_summary["raw_tensor_bytes"]) + int(optimizer_summary["raw_tensor_bytes"])

    evaluation_path = path.parent / "evaluation" / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    return {
        "seed": seed,
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "file_size_bytes": path.stat().st_size,
        "checkpoint_payload_keys": sorted(checkpoint.keys()),
        "best_epoch_zero_based": int(checkpoint["epoch"]),
        "best_epoch_completed_pass": int(checkpoint["epoch"]) + 1,
        "model_state": model_summary,
        "component_state": dict(sorted(components.items())),
        "optimizer_state": optimizer_summary,
        "metadata_and_serialization_overhead_bytes": path.stat().st_size - accounted,
        "classification_class_counts": checkpoint["class_counts"],
        "classification_loss_weights": checkpoint["class_weights"],
        "calibration_temperature": evaluation["calibration"]["temperature"],
    }


def build_audit() -> dict[str, object]:
    graphmvp = audit_graphmvp(ROOT / "third_party/checkpoints/graphmvp/pretraining_model.pth")
    esm2 = audit_esm2(ROOT / "models/pretrained/esm2_t12_35M_UR50D")
    checkpoints = [
        audit_m7_checkpoint(
            ROOT
            / "results/application/modeling/m7_graphmvp_cross_attention_4class"
            / f"formal_seed_{seed}/best.pt",
            seed,
        )
        for seed in SEEDS
    ]
    trainable_per_seed = int(checkpoints[0]["model_state"]["element_count"])
    if any(int(item["model_state"]["element_count"]) != trainable_per_seed for item in checkpoints):
        raise RuntimeError("三个正式 checkpoint 的模型参数量不一致")
    if any(item["classification_loss_weights"] != checkpoints[0]["classification_loss_weights"] for item in checkpoints):
        raise RuntimeError("三个正式 checkpoint 的分类损失权重不一致")
    return {
        "schema_version": "1.0.0",
        "audit_scope": "weights_only_no_evaluation_labels_read",
        "graphmvp": graphmvp,
        "esm2": esm2,
        "m7_checkpoints": checkpoints,
        "ensemble": {
            "method": "equal_weight_mean_of_three_frozen_seeds",
            "seed_weights": {str(seed): 1 / 3 for seed in SEEDS},
            "weights_fitted_on_validation": False,
            "m7_parameter_instances": trainable_per_seed * len(SEEDS),
            "shared_external_encoder_parameters": int(graphmvp["parameter_count"])
            + int(esm2["parameter_count"]),
            "total_loaded_parameter_instances": trainable_per_seed * len(SEEDS)
            + int(graphmvp["parameter_count"])
            + int(esm2["parameter_count"]),
        },
        "interpretation": {
            "checkpoint_file_size_is_not_pure_model_weight_size": True,
            "external_encoders_are_absent_from_m7_best_pt": True,
            "calibration_temperatures_are_sidecar_evaluation_values_not_model_parameters": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "results/application/modeling/m7_graphmvp_cross_attention_4class/model_weight_audit.json",
    )
    args = parser.parse_args()
    audit = build_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
