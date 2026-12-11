#!/usr/bin/env python3
"""对冻结 M12 test 一次性执行端点、五级标签和八场景评价。"""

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

from evaluate_m7_four_class import fit_temperature, json_finite
from train_m7_graphmvp_cross_attention import device_batch
from train_m8_bidirectional_fragment import M12Dataset, compute_m12_metrics
from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    M12EndpointAwareMultiTaskDelta,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.endpoint_tasks import (
    ENDPOINT_NAMES,
    ORDINAL_FIVE_CLASS_NAMES,
    ORDINAL_FIVE_SWAP_PERMUTATION,
)
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.m12_lifecycle import assert_m12_test_authorized
from bioisostere_pipeline.modeling.m8_data import (
    collate_m8,
    model_batch_m8,
    swap_model_batch_m8,
)
from bioisostere_pipeline.modeling.metrics import (
    ordinal_classification_metrics,
)


SCENARIO_NAMES = (
    "iid_seen_node_edge",
    "sequence_cluster_cold",
    "endpoint_component_cold",
    "molecule_scaffold_cold",
    "context_cold",
    "replacement_cold",
    "assay_cold",
    "multi_axis_cold",
)


@torch.inference_mode()
def infer(
    model: M12EndpointAwareMultiTaskDelta,
    dataset: M12Dataset,
    *,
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
    payload: dict[str, list[Any]] = {
        "truth": [],
        "labels": [],
        "class_mask": [],
        "endpoint": [],
        "prediction": [],
        "shared": [],
        "residual": [],
        "logits": [],
    }
    maximum_regression_error = 0.0
    maximum_probability_error = 0.0
    model.eval()
    for batch_index, batch in enumerate(loader):
        batch = device_batch(batch, device)
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor) and value.dtype in (torch.float16, torch.bfloat16):
                batch[key] = value.float()
        inputs = model_batch_m8(batch)
        output = model(inputs)
        if batch_index == 0:
            reverse = model(swap_model_batch_m8(inputs))
            maximum_regression_error = float(
                (output.regression + reverse.regression).abs().max()
            )
            maximum_probability_error = float(
                (
                    output.probabilities
                    - reverse.probabilities[:, list(ORDINAL_FIVE_SWAP_PERMUTATION)]
                )
                .abs()
                .max()
            )
        payload["truth"].extend(batch["delta"].cpu().tolist())
        payload["labels"].extend(batch["class_label"].cpu().tolist())
        payload["class_mask"].extend(batch["class_mask"].cpu().tolist())
        payload["endpoint"].extend(batch["endpoint"].cpu().tolist())
        payload["prediction"].extend(output.regression.float().cpu().tolist())
        payload["shared"].extend(output.regression_shared.float().cpu().tolist())
        payload["residual"].extend(
            output.regression_endpoint_residual.float().cpu().tolist()
        )
        payload["logits"].extend(output.logits.float().cpu().tolist())
    return {
        **{name: np.asarray(values) for name, values in payload.items()},
        "max_fp32_regression_antisymmetry_error": maximum_regression_error,
        "max_fp32_probability_swap_error": maximum_probability_error,
    }


def calibrate_by_endpoint(
    validation: dict[str, np.ndarray | float],
    test: dict[str, np.ndarray | float],
    class_weights: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    if class_weights.shape != (2, 5):
        raise ValueError(f"M12 checkpoint class_weights 必须为 [2,5]，实际 {class_weights.shape}")
    validation_endpoint = np.asarray(validation["endpoint"], dtype=np.int64)
    test_endpoint = np.asarray(test["endpoint"], dtype=np.int64)
    validation_logits = np.asarray(validation["logits"], dtype=np.float64)
    test_logits = np.asarray(test["logits"], dtype=np.float64)
    validation_labels = np.asarray(validation["labels"], dtype=np.int64)
    validation_mask = np.asarray(validation["class_mask"], dtype=bool)
    calibrated_probability = np.zeros_like(test_logits, dtype=np.float64)
    report: dict[str, Any] = {}
    for endpoint_index, endpoint_name in enumerate(ENDPOINT_NAMES):
        validation_selected = validation_mask & (validation_endpoint == endpoint_index)
        test_selected = test_endpoint == endpoint_index
        log_weight = np.log(np.clip(class_weights[endpoint_index], 1e-12, None))
        validation_prior = validation_logits[validation_selected] - log_weight[None, :]
        test_prior = test_logits[test_selected] - log_weight[None, :]
        temperature, fit = fit_temperature(
            validation_prior, validation_labels[validation_selected]
        )
        calibrated_probability[test_selected] = torch.softmax(
            torch.tensor(test_prior / temperature, dtype=torch.float64), dim=-1
        ).numpy()
        report[endpoint_name] = {
            "temperature": float(temperature),
            "fit": fit,
            "validation_rows": int(validation_selected.sum()),
            "test_rows": int(test_selected.sum()),
        }
    return calibrated_probability, report


def metrics_for_mask(
    arrays: dict[str, np.ndarray | float],
    probabilities: np.ndarray,
    selected: np.ndarray,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    indices = np.flatnonzero(selected)
    if len(indices) < 2:
        raise ValueError("评价切片至少需要两行")
    log_probability = np.log(np.clip(probabilities[indices], 1e-15, 1.0))
    return compute_m12_metrics(
        np.asarray(arrays["truth"])[indices].tolist(),
        np.asarray(arrays["prediction"])[indices].tolist(),
        np.asarray(arrays["labels"])[indices].tolist(),
        log_probability.tolist(),
        np.asarray(arrays["endpoint"])[indices].tolist(),
        np.asarray(arrays["class_mask"])[indices].tolist(),
        groups=None if groups is None else groups[indices].tolist(),
    )


def bootstrap_core(
    arrays: dict[str, np.ndarray | float],
    probabilities: np.ndarray,
    selected: np.ndarray,
    *,
    groups: np.ndarray | None,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    base_indices = np.flatnonzero(selected)
    if groups is None:
        units = None
        unit_count = len(base_indices)
        unit_name = "row"
    else:
        group_values = np.asarray(groups)[base_indices].astype(str)
        _, inverse = np.unique(group_values, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        boundaries = np.cumsum(np.bincount(inverse))[:-1]
        units = [base_indices[index] for index in np.split(order, boundaries)]
        unit_count = len(units)
        unit_name = "group"
    truth = np.asarray(arrays["truth"], dtype=np.float64)
    prediction = np.asarray(arrays["prediction"], dtype=np.float64)
    labels = np.asarray(arrays["labels"], dtype=np.int64)
    class_mask = np.asarray(arrays["class_mask"], dtype=bool)
    generator = np.random.default_rng(seed)
    values: dict[str, list[float]] = {
        "r2": [],
        "mae": [],
        "macro_f1": [],
        "quadratic_weighted_kappa": [],
    }
    for _ in range(resamples):
        if units is None:
            sampled = base_indices[
                generator.integers(0, len(base_indices), size=len(base_indices))
            ]
        else:
            chosen = generator.integers(0, len(units), size=len(units))
            sampled = np.concatenate([units[index] for index in chosen])
        selected_truth = truth[sampled]
        selected_prediction = prediction[sampled]
        residual = selected_prediction - selected_truth
        denominator = np.sum((selected_truth - selected_truth.mean()) ** 2)
        r2 = (
            float(1.0 - np.sum(residual**2) / denominator)
            if denominator > 0
            else float("nan")
        )
        if math.isfinite(r2):
            values["r2"].append(r2)
        values["mae"].append(float(np.mean(np.abs(residual))))
        valid = sampled[class_mask[sampled]]
        if len(valid):
            cls = ordinal_classification_metrics(
                labels[valid],
                probabilities[valid].argmax(axis=1),
                class_names=ORDINAL_FIVE_CLASS_NAMES,
            )
            values["macro_f1"].append(cls["macro_f1"])
            values["quadratic_weighted_kappa"].append(
                cls["quadratic_weighted_kappa"]
            )
    return {
        "sampling_unit": unit_name,
        "unit_count": unit_count,
        "resamples": resamples,
        "confidence_level": 0.95,
        "intervals": {
            name: {
                "lower": float(np.quantile(items, 0.025)) if items else None,
                "upper": float(np.quantile(items, 0.975)) if items else None,
                "valid_resamples": len(items),
            }
            for name, items in values.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--topology-cache", type=Path, required=True)
    parser.add_argument("--topology-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
    parser.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args()
    if not args.authorize_test:
        raise RuntimeError("正式 M12 test 必须显式提供 --authorize-test")
    if not torch.cuda.is_available():
        raise RuntimeError("M12 正式评价要求 CUDA")
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples 必须为正数")
    checkpoint = torch.load(args.checkpoint.resolve(), map_location="cpu", weights_only=False)
    manifest_payload = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    test_path = Path(manifest_payload["artifacts"]["test"]["path"])
    manifest = assert_m12_test_authorized(
        checkpoint=checkpoint,
        manifest_path=args.manifest,
        test_path=test_path,
    )
    config = checkpoint["config"]
    model = M12EndpointAwareMultiTaskDelta(
        dimension=384,
        heads=8,
        interaction_layers=int(config["interaction_layers"]),
        protein_latent_count=int(config["protein_latents"]),
        protein_layers=2,
        fragment_cross_layers=int(config["fragment_cross_layers"]),
        shell_hops=int(config.get("shell_hops", 2)),
        endpoint_dim=16,
        dropout=float(config["dropout"]),
        predict_log_variance=bool(config.get("predict_log_variance", False)),
    ).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    validation_path = Path(manifest["artifacts"]["validation"]["path"])
    dataset_options = {"protein_mode": str(config.get("protein_mode", "pooled"))}
    validation_dataset = M12Dataset(
        validation_path, args.esm_cache, args.graph_cache, args.topology_cache, **dataset_options
    )
    test_dataset = M12Dataset(
        test_path, args.esm_cache, args.graph_cache, args.topology_cache, **dataset_options
    )
    started = time.time()
    validation = infer(
        model,
        validation_dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        device=torch.device("cuda:0"),
    )
    test = infer(
        model,
        test_dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        device=torch.device("cuda:0"),
    )
    probabilities, calibration = calibrate_by_endpoint(
        validation, test, np.asarray(checkpoint["class_weights"], dtype=np.float64)
    )

    membership_path = test_path.parent / "test_scenario_membership.parquet"
    membership = pq.read_table(membership_path).to_pydict()
    evidence_ids = np.asarray(test_dataset.columns["evidence_id"], dtype=str)
    membership_ids = np.asarray(membership["evidence_id"], dtype=str)
    if not np.array_equal(evidence_ids, membership_ids):
        lookup = {value: index for index, value in enumerate(membership_ids)}
        try:
            membership_order = np.asarray([lookup[value] for value in evidence_ids])
        except KeyError as error:
            raise RuntimeError(f"test membership 缺少 evidence_id：{error}") from error
        membership = {
            name: np.asarray(values)[membership_order].tolist()
            for name, values in membership.items()
        }
    metadata = pq.read_table(
        test_path,
        columns=[
            "evidence_id",
            "quality_tier",
            "target_chembl_id",
            "sequence_cluster",
            "context_smiles",
            "undirected_replacement",
            "undirected_scaffold_pair",
            "assay_chembl_ids",
        ],
    ).to_pydict()
    if np.asarray(metadata["evidence_id"], dtype=str).tolist() != evidence_ids.tolist():
        raise RuntimeError("test metadata 与模型输入行顺序不一致")
    all_mask = np.ones(len(test_dataset), dtype=bool)
    masks: dict[str, np.ndarray] = {"all": all_mask}
    masks.update(
        {name: np.asarray(membership[name], dtype=bool) for name in SCENARIO_NAMES}
    )
    tier = np.asarray(metadata["quality_tier"], dtype=str)
    masks["tier1"] = tier == "Tier1_internal"
    masks["tier2"] = tier == "Tier2_local_not_Tier1"
    endpoint = np.asarray(test["endpoint"], dtype=np.int64)
    masks["ki"] = endpoint == 0
    masks["kd"] = endpoint == 1
    labels = np.asarray(test["labels"], dtype=np.int64)
    for index, name in enumerate(ORDINAL_FIVE_CLASS_NAMES):
        masks[f"true_class_{name}"] = labels == index

    cluster_groups = {
        "all": np.asarray(metadata["target_chembl_id"], dtype=str),
        "iid_seen_node_edge": np.asarray(metadata["target_chembl_id"], dtype=str),
        "sequence_cluster_cold": np.asarray(metadata["sequence_cluster"], dtype=str),
        "endpoint_component_cold": np.asarray(metadata["target_chembl_id"], dtype=str),
        "molecule_scaffold_cold": np.asarray(metadata["undirected_scaffold_pair"], dtype=str),
        "context_cold": np.asarray(metadata["context_smiles"], dtype=str),
        "replacement_cold": np.asarray(metadata["undirected_replacement"], dtype=str),
        "assay_cold": np.asarray(["|".join(value or []) for value in metadata["assay_chembl_ids"]], dtype=str),
        "multi_axis_cold": np.asarray(metadata["target_chembl_id"], dtype=str),
    }
    metrics = {
        name: metrics_for_mask(test, probabilities, mask, groups=cluster_groups.get(name))
        for name, mask in masks.items()
    }
    confidence_intervals: dict[str, Any] = {}
    for offset, name in enumerate(("all", *SCENARIO_NAMES)):
        confidence_intervals[name] = {
            "row": bootstrap_core(
                test,
                probabilities,
                masks[name],
                groups=None,
                resamples=args.bootstrap_resamples,
                seed=20260803 + offset,
            ),
            "cluster": bootstrap_core(
                test,
                probabilities,
                masks[name],
                groups=cluster_groups[name],
                resamples=args.bootstrap_resamples,
                seed=20261803 + offset,
            ),
        }

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prediction_columns: dict[str, Any] = {
        "evidence_id": evidence_ids.tolist(),
        "endpoint": [ENDPOINT_NAMES[index] for index in endpoint],
        "true_delta_pactivity": np.asarray(test["truth"]),
        "predicted_delta_pactivity": np.asarray(test["prediction"]),
        "predicted_shared_delta": np.asarray(test["shared"]),
        "predicted_endpoint_residual": np.asarray(test["residual"]),
        "true_ordinal_class_5": labels,
        "classification_mask": np.asarray(test["class_mask"], dtype=bool),
    }
    prediction_columns.update(
        {
            f"probability_{name}": probabilities[:, index]
            for index, name in enumerate(ORDINAL_FIVE_CLASS_NAMES)
        }
    )
    prediction_columns.update({name: masks[name] for name in SCENARIO_NAMES})
    prediction_path = output / "test_predictions.parquet"
    pq.write_table(pa.table(prediction_columns), prediction_path, compression="zstd")
    report = json_finite(
        {
            "schema_version": "1.0.0",
            "created_utc": utc_now(),
            "status": "completed_frozen_m12_test",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "validation_calibration": calibration,
            "metrics": metrics,
            "confidence_intervals": confidence_intervals,
            "prediction_artifact": {
                "path": str(prediction_path),
                "sha256": sha256_file(prediction_path),
            },
            "test_rows": len(test_dataset),
            "test_sha256": sha256_file(test_path),
            "topology_manifest_sha256": sha256_file(args.topology_manifest),
            "max_fp32_regression_antisymmetry_error": test[
                "max_fp32_regression_antisymmetry_error"
            ],
            "max_fp32_probability_swap_error": test[
                "max_fp32_probability_swap_error"
            ],
            "bootstrap_component_fallback_zh": "endpoint/multi-axis 缺少持久化 component ID 时按 target 聚类；正式解释必须注明。",
            "selection_use": "forbidden_test_is_not_reused_for_this_model_generation",
            "elapsed_seconds": time.time() - started,
        }
    )
    atomic_write_json(output / "evaluation.json", report)
    print(
        json.dumps(
            {
                "evaluation": str(output / "evaluation.json"),
                "test_r2": metrics["all"]["regression"]["r2"],
                "ki_r2": metrics["all"]["endpoints"]["Ki"]["regression"]["r2"],
                "kd_r2": metrics["all"]["endpoints"]["Kd"]["regression"]["r2"],
                "macro_f1_5": metrics["all"]["classification"]["macro_f1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
