#!/usr/bin/env python3
"""在已打开的 M12 test 上对 M13 执行 post-hoc 多场景概率评价。"""

from __future__ import annotations

import argparse
import json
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

from evaluate_m7_four_class import json_finite
from evaluate_m12_multiscenario import SCENARIO_NAMES, bootstrap_core, metrics_for_mask
from train_m7_graphmvp_cross_attention import device_batch
from train_m8_bidirectional_fragment import M12Dataset
from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    M13ProbabilisticEndpointDelta,
)
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.endpoint_tasks import (
    ENDPOINT_NAMES,
    ORDINAL_FIVE_CLASS_NAMES,
    ORDINAL_FIVE_SWAP_PERMUTATION,
    gaussian_predictive_metrics,
    normal_five_class_probabilities,
)
from bioisostere_pipeline.modeling.m13_lifecycle import (
    assert_m13_posthoc_test_authorized,
)
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.m8_data import (
    collate_m8,
    model_batch_m8,
    swap_model_batch_m8,
)


@torch.inference_mode()
def infer(
    model: M13ProbabilisticEndpointDelta,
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
        "log_variance": [],
        "probabilities": [],
    }
    maximum_regression_error = 0.0
    maximum_scale_error = 0.0
    maximum_probability_error = 0.0
    maximum_distribution_consistency_error = 0.0
    model.eval()
    for batch_index, batch in enumerate(loader):
        batch = device_batch(batch, device)
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor) and value.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                batch[key] = value.float()
        inputs = model_batch_m8(batch)
        output = model(inputs)
        if output.log_variance is None:
            raise RuntimeError("M13 推理必须输出 log_variance")
        probabilities = output.probabilities
        derived = normal_five_class_probabilities(
            output.regression, output.log_variance
        )
        maximum_distribution_consistency_error = max(
            maximum_distribution_consistency_error,
            float((probabilities - derived).abs().max()),
        )
        if batch_index == 0:
            reverse = model(swap_model_batch_m8(inputs))
            if reverse.log_variance is None:
                raise RuntimeError("M13 反向推理缺少 log_variance")
            maximum_regression_error = float(
                (output.regression + reverse.regression).abs().max()
            )
            maximum_scale_error = float(
                (output.log_variance - reverse.log_variance).abs().max()
            )
            maximum_probability_error = float(
                (
                    probabilities
                    - reverse.probabilities[
                        :, list(ORDINAL_FIVE_SWAP_PERMUTATION)
                    ]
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
        payload["log_variance"].extend(output.log_variance.float().cpu().tolist())
        payload["probabilities"].extend(probabilities.float().cpu().tolist())
    return {
        **{name: np.asarray(values) for name, values in payload.items()},
        "max_fp32_regression_antisymmetry_error": maximum_regression_error,
        "max_fp32_log_variance_symmetry_error": maximum_scale_error,
        "max_fp32_probability_swap_error": maximum_probability_error,
        "max_distribution_consistency_error": maximum_distribution_consistency_error,
    }


def probabilistic_metrics_for_mask(
    arrays: dict[str, np.ndarray | float], selected: np.ndarray
) -> dict[str, Any]:
    indices = np.flatnonzero(selected)
    probabilities = np.asarray(arrays["probabilities"], dtype=np.float64)
    result = metrics_for_mask(arrays, probabilities, selected)
    result["probabilistic_regression"] = gaussian_predictive_metrics(
        np.asarray(arrays["truth"])[indices],
        np.asarray(arrays["prediction"])[indices],
        np.asarray(arrays["log_variance"])[indices],
    )
    return result


def _align_membership(
    membership: dict[str, list[Any]], evidence_ids: np.ndarray
) -> dict[str, list[Any]]:
    membership_ids = np.asarray(membership["evidence_id"], dtype=str)
    if np.array_equal(evidence_ids, membership_ids):
        return membership
    lookup = {value: index for index, value in enumerate(membership_ids)}
    try:
        order = np.asarray([lookup[value] for value in evidence_ids])
    except KeyError as error:
        raise RuntimeError(f"test membership 缺少 evidence_id：{error}") from error
    return {
        name: np.asarray(values)[order].tolist() for name, values in membership.items()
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
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
    parser.add_argument("--authorize-posthoc-test", action="store_true")
    args = parser.parse_args()
    if not args.authorize_posthoc_test:
        raise RuntimeError("M13 使用已打开 M12 test 必须显式授权 post-hoc 评价")
    if not torch.cuda.is_available():
        raise RuntimeError("M13 多场景评价要求 CUDA")
    if args.bootstrap_resamples < 1:
        raise ValueError("bootstrap-resamples 必须为正数")
    checkpoint = torch.load(
        args.checkpoint.resolve(), map_location="cpu", weights_only=False
    )
    manifest_payload = json.loads(
        args.manifest.resolve().read_text(encoding="utf-8")
    )
    test_path = Path(manifest_payload["artifacts"]["test"]["path"])
    manifest = assert_m13_posthoc_test_authorized(
        checkpoint=checkpoint,
        manifest_path=args.manifest,
        test_path=test_path,
    )
    config = dict(checkpoint["config"])
    model = M13ProbabilisticEndpointDelta(
        dimension=384,
        heads=8,
        interaction_layers=int(config["interaction_layers"]),
        protein_latent_count=int(config["protein_latents"]),
        protein_layers=2,
        fragment_cross_layers=int(config["fragment_cross_layers"]),
        shell_hops=int(config.get("shell_hops", 2)),
        endpoint_dim=16,
        dropout=float(config["dropout"]),
        sigma_floor=float(config.get("sigma_floor", 0.05)),
        initial_sigma=float(config.get("initial_sigma", 0.40)),
        scale_mode=str(config.get("scale_mode", "heteroscedastic")),
        detach_scale_features=bool(config.get("detach_scale_features", False)),
        kd_residual_adapter_dim=int(config.get("kd_residual_adapter_dim", 0)),
    ).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    dataset_options = {"protein_mode": str(config.get("protein_mode", "pooled"))}
    validation_path = Path(manifest["artifacts"]["validation"]["path"])
    validation_dataset = M12Dataset(
        validation_path,
        args.esm_cache,
        args.graph_cache,
        args.topology_cache,
        **dataset_options,
    )
    test_dataset = M12Dataset(
        test_path,
        args.esm_cache,
        args.graph_cache,
        args.topology_cache,
        **dataset_options,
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
    probabilities = np.asarray(test["probabilities"], dtype=np.float64)

    membership_path = test_path.parent / "test_scenario_membership.parquet"
    membership = _align_membership(
        pq.read_table(membership_path).to_pydict(),
        np.asarray(test_dataset.columns["evidence_id"], dtype=str),
    )
    evidence_ids = np.asarray(test_dataset.columns["evidence_id"], dtype=str)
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

    masks: dict[str, np.ndarray] = {
        "all": np.ones(len(test_dataset), dtype=bool)
    }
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
    metrics = {
        name: probabilistic_metrics_for_mask(test, mask)
        for name, mask in masks.items()
    }
    validation_metrics = probabilistic_metrics_for_mask(
        validation, np.ones(len(validation_dataset), dtype=bool)
    )

    cluster_groups = {
        "all": np.asarray(metadata["target_chembl_id"], dtype=str),
        "iid_seen_node_edge": np.asarray(metadata["target_chembl_id"], dtype=str),
        "sequence_cluster_cold": np.asarray(metadata["sequence_cluster"], dtype=str),
        "endpoint_component_cold": np.asarray(metadata["target_chembl_id"], dtype=str),
        "molecule_scaffold_cold": np.asarray(metadata["undirected_scaffold_pair"], dtype=str),
        "context_cold": np.asarray(metadata["context_smiles"], dtype=str),
        "replacement_cold": np.asarray(metadata["undirected_replacement"], dtype=str),
        "assay_cold": np.asarray(
            ["|".join(value or []) for value in metadata["assay_chembl_ids"]],
            dtype=str,
        ),
        "multi_axis_cold": np.asarray(metadata["target_chembl_id"], dtype=str),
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
                seed=20260813 + offset,
            ),
            "cluster": bootstrap_core(
                test,
                probabilities,
                masks[name],
                groups=cluster_groups[name],
                resamples=args.bootstrap_resamples,
                seed=20261813 + offset,
            ),
        }

    sigma = np.exp(0.5 * np.asarray(test["log_variance"], dtype=np.float64))
    prediction = np.asarray(test["prediction"], dtype=np.float64)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    prediction_columns: dict[str, Any] = {
        "evidence_id": evidence_ids.tolist(),
        "endpoint": [ENDPOINT_NAMES[index] for index in endpoint],
        "true_delta_pactivity": np.asarray(test["truth"]),
        "predicted_delta_pactivity": prediction,
        "predicted_shared_delta": np.asarray(test["shared"]),
        "predicted_endpoint_residual": np.asarray(test["residual"]),
        "predicted_standard_deviation": sigma,
        "predicted_log_variance": np.asarray(test["log_variance"]),
        "prediction_interval_80_lower": prediction - 1.2815515655446004 * sigma,
        "prediction_interval_80_upper": prediction + 1.2815515655446004 * sigma,
        "prediction_interval_95_lower": prediction - 1.959963984540054 * sigma,
        "prediction_interval_95_upper": prediction + 1.959963984540054 * sigma,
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
            "status": "completed_posthoc_opened_m12_test_for_m13",
            "claim_boundary": "development_comparison_only_not_blind_not_confirmatory",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "probability_calibration": {
                "method": "none_raw_normal_cdf_mass",
                "reason": "independent logits temperature would violate the unified distribution contract",
            },
            "validation_metrics": validation_metrics,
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
            "max_fp32_log_variance_symmetry_error": test[
                "max_fp32_log_variance_symmetry_error"
            ],
            "max_fp32_probability_swap_error": test[
                "max_fp32_probability_swap_error"
            ],
            "max_distribution_consistency_error": test[
                "max_distribution_consistency_error"
            ],
            "selection_use": "forbidden_posthoc_test_not_reused_for_m13_selection",
            "elapsed_seconds": time.time() - started,
        }
    )
    atomic_write_json(output / "evaluation.json", report)
    print(
        json.dumps(
            {
                "evaluation": str(output / "evaluation.json"),
                "claim_boundary": report["claim_boundary"],
                "test_r2": metrics["all"]["regression"]["r2"],
                "ki_r2": metrics["all"]["endpoints"]["Ki"]["regression"]["r2"],
                "kd_r2": metrics["all"]["endpoints"]["Kd"]["regression"]["r2"],
                "gaussian_nll": metrics["all"]["probabilistic_regression"][
                    "gaussian_nll"
                ],
                "coverage_95": metrics["all"]["probabilistic_regression"][
                    "coverage_95"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
