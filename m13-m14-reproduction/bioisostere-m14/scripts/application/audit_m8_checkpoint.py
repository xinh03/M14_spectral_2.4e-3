#!/usr/bin/env python3
"""审计 M8/M9 checkpoint 的架构、参数量、dtype、有限性与可复现哈希。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from train_m8_bidirectional_fragment import model_state_sha256
from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    M8BidirectionalMoleculeFragmentDelta,
    M9MultiScaleBidirectionalDelta,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model_version = str(config.get("model_version", "m8"))
    model_class = M8BidirectionalMoleculeFragmentDelta if model_version == "m8" else M9MultiScaleBidirectionalDelta
    model_options = dict(
        dimension=384,
        heads=8,
        interaction_layers=int(config["interaction_layers"]),
        protein_latent_count=int(config["protein_latents"]),
        protein_layers=2,
        fragment_cross_layers=int(config["fragment_cross_layers"]),
        endpoint_dim=16,
        class_count=4,
        dropout=float(config["dropout"]),
    )
    if model_version == "m9":
        model_options["shell_hops"] = int(config.get("shell_hops", 2))
    model = model_class(**model_options)
    model.load_state_dict(checkpoint["model"], strict=True)
    groups = (
        "atom_projection", "protein_encoder", "interaction_layers",
        "fragment_cross_blocks", "fragment_pool", "readout", "endpoint_embedding", "head",
    )
    by_module = {
        prefix: sum(parameter.numel() for name, parameter in model.named_parameters() if name.startswith(prefix))
        for prefix in groups
    }
    tensors = list(model.state_dict().values())
    nonfinite = sum(int((~torch.isfinite(value)).sum()) for value in tensors if value.is_floating_point())
    report = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_bytes": args.checkpoint.resolve().stat().st_size,
        "epoch": int(checkpoint["epoch"]),
        "metrics": checkpoint["metrics"],
        "architecture": {
            "class": type(model).__name__,
            "interaction_layers": int(config["interaction_layers"]),
            "fragment_cross_layers": int(config["fragment_cross_layers"]),
            "dimension": 384,
            "heads": 8,
            "protein_latents": int(config["protein_latents"]),
            "protein_mode": str(config.get("protein_mode", "pooled")),
            "shell_hops": int(config.get("shell_hops", 0)) if model_version == "m9" else None,
        },
        "weights": {
            "parameter_elements": sum(parameter.numel() for parameter in model.parameters()),
            "state_tensor_count": len(model.state_dict()),
            "parameter_tensor_count": len(list(model.parameters())),
            "by_module": by_module,
            "dtype_tensor_counts": dict(Counter(str(value.dtype) for value in tensors)),
            "nonfinite_elements": nonfinite,
            "state_sha256": model_state_sha256(model),
            "all_parameters_trainable": all(parameter.requires_grad for parameter in model.parameters()),
        },
        "optimizer_present": "optimizer" in checkpoint,
        "class_weights": checkpoint.get("class_weights"),
        "data_mutation": False,
    }
    if nonfinite:
        raise FloatingPointError(f"checkpoint 含 {nonfinite} 个 NaN/Inf 元素")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
