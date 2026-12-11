#!/usr/bin/env python3
"""用 IID 校准集校准，并在冻结能力测试上分切片评价 M8/M9 双头模型。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from evaluate_m7_four_class import fit_temperature, json_finite, metrics_for
from train_m7_graphmvp_cross_attention import FOUR_CLASS_NAMES, device_batch
from train_m8_bidirectional_fragment import M8Dataset
from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    M8BidirectionalMoleculeFragmentDelta,
    M9MultiScaleBidirectionalDelta,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.m8_data import (
    collate_m8,
    model_batch_m8,
    swap_model_batch_m8,
)


@torch.inference_mode()
def infer(
    model,
    dataset: M8Dataset,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_m8,
        persistent_workers=workers > 0,
        pin_memory=True,
    )
    truth: list[float] = []
    labels: list[int] = []
    masks: list[bool] = []
    prediction: list[float] = []
    logits: list[list[float]] = []
    maximum_antisymmetry = 0.0
    model.eval()
    for batch_index, batch in enumerate(loader):
        batch = device_batch(batch, device)
        # 固定 fp32 正式评价，避免 batch padding 与 BF16 kernel 引入可变舍入。
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor) and value.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                batch[key] = value.float()
        model_inputs = model_batch_m8(batch)
        output = model(model_inputs)
        if batch_index == 0:
            reverse = model(swap_model_batch_m8(model_inputs))
            maximum_antisymmetry = max(
                maximum_antisymmetry,
                float((output.regression + reverse.regression).abs().max()),
            )
        truth.extend(batch["delta"].cpu().tolist())
        labels.extend(batch["class_label"].cpu().tolist())
        masks.extend(batch["class_mask"].cpu().tolist())
        prediction.extend(output.regression.float().cpu().tolist())
        logits.extend(output.logits.float().cpu().tolist())
    return {
        "truth": np.asarray(truth),
        "labels": np.asarray(labels),
        "class_mask": np.asarray(masks, dtype=bool),
        "prediction": np.asarray(prediction),
        "logits": np.asarray(logits),
        "max_fp32_antisymmetry_error": maximum_antisymmetry,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/processed/application/m7/support_sets/S300k.parquet"))
    parser.add_argument("--calibration", type=Path, default=Path("data/processed/application/m7/support_sets/inner_calibration.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"))
    parser.add_argument("--graph-cache", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.lmdb"))
    parser.add_argument("--esm-cache", type=Path, default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"))
    parser.add_argument("--topology-cache", type=Path, default=Path("data/processed/application/m8/features/topology_fragment.lmdb"))
    parser.add_argument("--topology-manifest", type=Path, default=Path("data/processed/application/m8/features/topology_fragment.manifest.json"))
    parser.add_argument("--protein-residue-cache", type=Path, default=Path("data/processed/application/m7/features/esm2_residue_tokens.lmdb"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("M8 正式评价要求 CUDA")
    device = torch.device("cuda:0")
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model_version = str(config.get("model_version", "m8"))
    protein_mode = str(config.get("protein_mode", "pooled"))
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
    model = model_class(**model_options).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    dataset_options = {
        "protein_mode": protein_mode,
        "protein_residue_cache_path": args.protein_residue_cache if protein_mode == "residue" else None,
    }
    calibration = M8Dataset(args.calibration, args.esm_cache, args.graph_cache, args.topology_cache, **dataset_options)
    validation = M8Dataset(args.validation, args.esm_cache, args.graph_cache, args.topology_cache, **dataset_options)
    started = time.time()
    cal = infer(model, calibration, args.batch_size, args.workers, device)
    val = infer(model, validation, args.batch_size, args.workers, device)
    weights = np.asarray(checkpoint["class_weights"], dtype=np.float64)
    cal_prior = cal["logits"] - np.log(weights)[None, :]
    val_prior = val["logits"] - np.log(weights)[None, :]
    calibration_mask = cal["class_mask"]
    temperature, temperature_fit = fit_temperature(
        cal_prior[calibration_mask], cal["labels"][calibration_mask]
    )
    raw_probability = torch.softmax(torch.tensor(val["logits"]), -1).numpy()
    prior_probability = torch.softmax(torch.tensor(val_prior), -1).numpy()
    calibrated_probability = torch.softmax(
        torch.tensor(val_prior / temperature), -1
    ).numpy()

    clean_indices = np.flatnonzero(val["class_mask"])
    train_table = pq.read_table(
        args.train,
        columns=["molecule_a_id", "molecule_b_id", "context_smiles", "undirected_replacement"],
    )
    seen_molecules = set(train_table["molecule_a_id"].to_pylist()) | set(
        train_table["molecule_b_id"].to_pylist()
    )
    seen_contexts = set(train_table["context_smiles"].to_pylist())
    seen_replacements = set(train_table["undirected_replacement"].to_pylist())
    columns = validation.columns
    slice_masks: dict[str, np.ndarray] = {
        "all": np.ones(len(validation), dtype=bool),
        "classification_nonconflict": val["class_mask"],
        "tier1": np.asarray(columns["quality_tier"]) == "Tier1_internal",
        "tier2": np.asarray(columns["quality_tier"]) == "Tier2_local_not_Tier1",
        "ki": np.char.upper(np.asarray(columns["standard_type"], dtype=str)) == "KI",
        "kd": np.char.upper(np.asarray(columns["standard_type"], dtype=str)) == "KD",
        "replacement_seen": np.asarray([value in seen_replacements for value in columns["undirected_replacement"]]),
        "replacement_cold": np.asarray([value not in seen_replacements for value in columns["undirected_replacement"]]),
        "context_seen": np.asarray([value in seen_contexts for value in columns["context_smiles"]]),
        "context_cold": np.asarray([value not in seen_contexts for value in columns["context_smiles"]]),
        "both_molecules_seen": np.asarray([
            left in seen_molecules and right in seen_molecules
            for left, right in zip(columns["molecule_a_id"], columns["molecule_b_id"])
        ]),
        "one_or_both_molecules_cold": np.asarray([
            not (left in seen_molecules and right in seen_molecules)
            for left, right in zip(columns["molecule_a_id"], columns["molecule_b_id"])
        ]),
        "exact_delta_zero": val["truth"] == 0.0,
    }
    for index, name in enumerate(FOUR_CLASS_NAMES):
        slice_masks[f"true_class_{name}"] = val["labels"] == index
    slices = {
        name: metrics_for(np.flatnonzero(mask), val, calibrated_probability)
        for name, mask in slice_masks.items()
        if mask.sum() >= 2
    }
    raw = metrics_for(clean_indices, val, raw_probability)
    prior = metrics_for(clean_indices, val, prior_probability)
    calibrated = metrics_for(clean_indices, val, calibrated_probability)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prediction_table = pa.table({
        "evidence_id": columns["evidence_id"],
        "true_delta_pactivity": val["truth"],
        "predicted_delta_pactivity": val["prediction"],
        "true_four_class": columns["activity_four_class"],
        "four_class_conflict": columns["four_class_conflict"],
        **{
            f"probability_{name}": calibrated_probability[:, index]
            for index, name in enumerate(FOUR_CLASS_NAMES)
        },
    })
    prediction_path = output / "validation_predictions.parquet"
    pq.write_table(prediction_table, prediction_path, compression="zstd")
    report = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "status": "completed",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "train": {"path": str(args.train.resolve()), "sha256": sha256_file(args.train), "rows": train_table.num_rows},
        "calibration": {
            "path": str(args.calibration.resolve()), "sha256": sha256_file(args.calibration),
            "rows": len(calibration), "nonconflict_rows": int(calibration_mask.sum()),
            "temperature": temperature, "temperature_fit": temperature_fit,
        },
        "frozen_capability_test": {
            "path": str(args.validation.resolve()), "sha256": sha256_file(args.validation),
            "rows": len(validation), "raw_nonconflict": raw,
            "prior_corrected_nonconflict": prior,
            "calibrated_nonconflict": calibrated, "slices_calibrated": slices,
        },
        "topology_manifest": {"path": str(args.topology_manifest.resolve()), "sha256": sha256_file(args.topology_manifest)},
        "prediction_artifact": {"path": str(prediction_path), "sha256": sha256_file(prediction_path)},
        "elapsed_seconds": time.time() - started,
        "inference_precision": "fp32",
        "max_fp32_antisymmetry_error": float(val["max_fp32_antisymmetry_error"]),
        "data_mutation": False,
        "selection_use": "forbidden; model_and_hyperparameters_frozen_before_this_run",
        "model_version": model_version,
        "protein_mode": protein_mode,
        "zero_boundary_note_zh": "Δ=0 按定义进入 0≤Δ≤1；方向交换时该点不是严格四类置换闭包，故单列 exact_delta_zero。",
    }
    report = json_finite(report)
    atomic_write_json(output / "evaluation.json", report)
    print(json.dumps({
        "output": str(output / "evaluation.json"),
        "temperature": temperature,
        "validation_r2": calibrated["regression"]["r2"],
        "validation_mae": calibrated["regression"]["mae"],
        "validation_mcc": calibrated["classification"]["mcc"],
        "validation_macro_f1": calibrated["classification"]["macro_f1"],
        "max_fp32_antisymmetry_error": report["max_fp32_antisymmetry_error"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
