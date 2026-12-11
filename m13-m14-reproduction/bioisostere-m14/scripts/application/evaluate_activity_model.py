#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.features import MolecularFeatureConfig, ProteinFeatureConfig
from bioisostere_pipeline.modeling.metrics import (
    antisymmetry_metrics,
    bootstrap_confidence_intervals,
    classification_metrics,
    prediction_distribution,
    probabilistic_classification_metrics,
    regression_metrics,
)
from bioisostere_pipeline.modeling.models import build_model
from bioisostere_pipeline.modeling.lifecycle import (
    ModelLifecycleError,
    complete_test_evaluation,
    fail_test_evaluation,
    start_test_evaluation,
)
from bioisostere_pipeline.modeling.training import class_indices, move_batch, reverse_batch
from scripts.application.train_activity_model import (
    CachedBatchIterableDataset,
    PartitionFeatureDataset,
    PartitionResolver,
    feature_cache_key,
    graph_collate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="冻结 checkpoint 的一次性严格测试评估")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/application/modeling.json")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--architecture", help="可选一致性断言；实际值从 checkpoint 恢复")
    parser.add_argument("--hidden-dim", type=int, help="可选一致性断言")
    parser.add_argument("--dropout", type=float, help="可选一致性断言")
    parser.add_argument("--gnn-layers", type=int, help="可选一致性断言")
    parser.add_argument(
        "--protein-kernels",
        type=lambda value: tuple(int(item) for item in value.split(",")),
        help="可选一致性断言，例如 3,5,7",
    )
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--raw-feature-fallback", action="store_true")
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--bootstrap-resamples", type=int, default=0)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    parser.add_argument(
        "--bootstrap-unit",
        choices=("auto", "row", "sequence_cluster"),
        default="auto",
        help="auto 对序列冷启动主拆分强制使用 sequence_cluster，其他拆分明确使用 row",
    )
    parser.add_argument("--predictions-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frozen-candidate-manifest",
        type=Path,
        help="test 必需：由 freeze_model_candidate.py 生成的不可变候选清单",
    )
    parser.add_argument(
        "--test-authorization",
        type=Path,
        help="test 必需：一次性授权文件；validation 不得使用",
    )
    return parser.parse_args()


def resolve_checkpoint_model_metadata(
    checkpoint: Mapping[str, Any],
    cli_assertions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = dict(checkpoint.get("model_metadata") or {})
    required = ("architecture", "hidden_dim", "dropout", "gnn_layers", "protein_kernels")
    missing = [field for field in required if field not in metadata]
    if missing:
        raise RuntimeError(
            "checkpoint 缺少严格重建模型所需的 model_metadata：" + ", ".join(missing)
        )
    resolved = {
        "architecture": str(metadata["architecture"]),
        "hidden_dim": int(metadata["hidden_dim"]),
        "dropout": float(metadata["dropout"]),
        "gnn_layers": int(metadata["gnn_layers"]),
        "protein_kernels": tuple(int(value) for value in metadata["protein_kernels"]),
        "molecule": metadata.get("molecule"),
        "protein": metadata.get("protein"),
    }
    for field, supplied in (cli_assertions or {}).items():
        if supplied is None or field not in required:
            continue
        expected = resolved[field]
        normalized = tuple(supplied) if field == "protein_kernels" else supplied
        equal = (
            math.isclose(float(normalized), float(expected), rel_tol=0, abs_tol=1e-12)
            if field == "dropout"
            else normalized == expected
        )
        if not equal:
            raise RuntimeError(
                f"评估 CLI 的 {field}={normalized!r} 与 checkpoint={expected!r} 不兼容；"
                "禁止用手填参数覆盖训练架构"
            )
    return resolved


def write_prediction_parquet(
    path: Path,
    *,
    regression_truth: np.ndarray,
    regression_prediction: np.ndarray,
    reverse_regression: np.ndarray,
    class_truth: np.ndarray,
    forward_probability: np.ndarray,
    reverse_probability: np.ndarray,
    protein_index: np.ndarray | None = None,
    protein_sequence_sha256: np.ndarray | None = None,
    sequence_cluster: np.ndarray | None = None,
) -> None:
    count = len(regression_truth)
    if not all(
        len(values) == count
        for values in (
            regression_prediction,
            reverse_regression,
            class_truth,
            forward_probability,
            reverse_probability,
        )
    ):
        raise ValueError("行级预测数组长度不一致")
    columns: dict[str, Any] = {
            "evaluation_order_index": pa.array(np.arange(count), type=pa.int64()),
            "delta_pactivity": pa.array(regression_truth, type=pa.float32()),
            "predicted_delta_pactivity": pa.array(regression_prediction, type=pa.float32()),
            "reverse_predicted_delta_pactivity": pa.array(reverse_regression, type=pa.float32()),
            "regression_error": pa.array(
                regression_prediction - regression_truth, type=pa.float32()
            ),
            "regression_antisymmetry_error": pa.array(
                regression_prediction + reverse_regression, type=pa.float32()
            ),
            "mean_probability_swap_error": pa.array(
                np.mean(
                    np.abs(forward_probability - reverse_probability[:, [2, 1, 0]]),
                    axis=1,
                ),
                type=pa.float32(),
            ),
            "true_class_index": pa.array(class_truth, type=pa.int8()),
            "predicted_class_index": pa.array(
                forward_probability.argmax(axis=1), type=pa.int8()
            ),
            **{
                f"forward_probability_{name}": pa.array(
                    forward_probability[:, index], type=pa.float32()
                )
                for index, name in enumerate(("decreased", "conserved", "increased"))
            },
            **{
                f"reverse_probability_{name}": pa.array(
                    reverse_probability[:, index], type=pa.float32()
                )
                for index, name in enumerate(("decreased", "conserved", "increased"))
            },
        }
    if protein_index is not None:
        if len(protein_index) != count:
            raise ValueError("protein_index 与行级预测长度不一致")
        columns["protein_index"] = pa.array(protein_index, type=pa.int32())
    if protein_sequence_sha256 is not None:
        if len(protein_sequence_sha256) != count:
            raise ValueError("protein sequence SHA256 与行级预测长度不一致")
        columns["protein_sequence_sha256"] = pa.array(
            protein_sequence_sha256.tolist(), type=pa.string()
        )
    if sequence_cluster is not None:
        if len(sequence_cluster) != count:
            raise ValueError("sequence cluster 与行级预测长度不一致")
        columns["sequence_cluster"] = pa.array(sequence_cluster.tolist(), type=pa.string())
    table = pa.table(columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, compression="zstd", use_dictionary=True)
    temporary.replace(path)


def map_protein_indices_to_sequence_clusters(
    protein_indices: np.ndarray,
    cache_manifest: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    sequence_by_index = cache_manifest.get("protein_sequence_sha256_by_index")
    if not sequence_by_index:
        raise RuntimeError("cache manifest 缺少 protein_sequence_sha256_by_index")
    cluster_path = split_manifest.get("sequence_clusters")
    if not cluster_path:
        raise RuntimeError("split manifest 缺少冻结 sequence_clusters 映射")
    cluster_table = pq.read_table(cluster_path, columns=["sequence_sha256", "sequence_cluster"])
    cluster_by_sequence: dict[str, str] = {}
    for row in cluster_table.to_pylist():
        sequence_hash = str(row["sequence_sha256"])
        cluster = str(row["sequence_cluster"])
        previous = cluster_by_sequence.setdefault(sequence_hash, cluster)
        if previous != cluster:
            raise RuntimeError(f"序列 {sequence_hash} 被映射到多个冻结 cluster")
    indices = np.asarray(protein_indices, dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= len(sequence_by_index)):
        raise RuntimeError("预测中的 protein_index 超出 cache manifest 范围")
    sequence_hashes = np.asarray(
        [str(sequence_by_index[index]) for index in indices], dtype=object
    )
    missing = sorted({value for value in sequence_hashes if value not in cluster_by_sequence})
    if missing:
        raise RuntimeError(f"冻结 sequence_clusters 缺少 {len(missing)} 条预测序列")
    clusters = np.asarray([cluster_by_sequence[value] for value in sequence_hashes], dtype=object)
    return sequence_hashes, clusters


def _run_evaluation(args: argparse.Namespace) -> None:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    resolver = PartitionResolver(args.split_manifest, load_assignments=False)
    dataset_path = Path(resolver.manifest["input_path"])
    if sha256_file(dataset_path) != resolver.manifest["input_sha256"]:
        raise RuntimeError("数据集 SHA256 与 split manifest 不一致，拒绝评估")
    molecule_cfg = MolecularFeatureConfig(
        radius=int(config["features"]["molecule_pair"]["fingerprint"]["radius"]),
        n_bits=int(config["features"]["molecule_pair"]["fingerprint"]["n_bits"]),
        include_chirality=bool(
            config["features"]["molecule_pair"]["fingerprint"]["include_chirality"]
        ),
    )
    protein_cfg = ProteinFeatureConfig(
        kmer_sizes=tuple(config["features"]["protein"]["kmer_sizes"]),
        hashed_dimension=int(config["features"]["protein"]["hashed_kmer_dimension"]),
        max_tokens=int(config["features"]["protein"]["max_tokens"]),
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_metadata = resolve_checkpoint_model_metadata(
        checkpoint,
        {
            "architecture": args.architecture,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "gnn_layers": args.gnn_layers,
            "protein_kernels": args.protein_kernels,
        },
    )
    if model_metadata["molecule"] is not None:
        current = json.loads(json.dumps(molecule_cfg.__dict__))
        if model_metadata["molecule"] != current:
            raise RuntimeError("checkpoint 的分子特征配置与当前 config 不一致")
    if model_metadata["protein"] is not None:
        current = json.loads(json.dumps(protein_cfg.__dict__))
        checkpoint_protein = json.loads(json.dumps(model_metadata["protein"]))
        if checkpoint_protein != current:
            raise RuntimeError("checkpoint 的蛋白特征配置与当前 config 不一致")
    architecture = model_metadata["architecture"]
    model = build_model(
        architecture,
        molecule_dim=molecule_cfg.n_bits + 8,
        protein_dim=protein_cfg.hashed_dimension,
        hidden_dim=model_metadata["hidden_dim"],
        dropout=model_metadata["dropout"],
        gnn_layers=model_metadata["gnn_layers"],
        protein_kernels=model_metadata["protein_kernels"],
    )
    expected_split = checkpoint.get("compatibility_hashes", {}).get("split_manifest")
    if expected_split and expected_split != resolver.sha256:
        raise RuntimeError("checkpoint 与 split manifest SHA256 不一致")
    expected_dataset = checkpoint.get("compatibility_hashes", {}).get("dataset")
    if expected_dataset and expected_dataset != resolver.manifest["input_sha256"]:
        raise RuntimeError("checkpoint 与评估数据集 SHA256 不一致")
    model.load_state_dict(checkpoint["model"])
    cache_key = feature_cache_key(
        dataset_sha256=resolver.manifest["input_sha256"],
        split_manifest_sha256=resolver.sha256,
        molecule_config=molecule_cfg,
        protein_config=protein_cfg,
    )
    cache_directory = args.feature_cache or (
        PROJECT_ROOT / config["paths"]["feature_cache_root"] / resolver.split_id / cache_key
    )
    use_cache = (cache_directory / "manifest.json").exists() and not args.raw_feature_fallback
    cache_manifest: dict[str, Any] | None = None
    if use_cache:
        cache_manifest = json.loads(
            (cache_directory / "manifest.json").read_text(encoding="utf-8")
        )
        if cache_manifest.get("dataset_sha256") != resolver.manifest["input_sha256"]:
            raise RuntimeError("特征缓存与评估数据 SHA256 不一致")
        if cache_manifest.get("split_manifest_sha256") != resolver.sha256:
            raise RuntimeError("特征缓存与评估 split manifest 不一致")
        expected_cache = checkpoint.get("compatibility_hashes", {}).get("feature_cache")
        if expected_cache and expected_cache != cache_manifest.get("cache_contract_sha256"):
            raise RuntimeError("checkpoint 与评估特征缓存合同不一致")
        dataset = CachedBatchIterableDataset(
            cache_directory,
            args.partition,
            architecture,
            batch_size=args.batch_size,
            seed=int(config["training"]["seed_list"][0]),
            equalize_ddp_steps=False,
            verify_integrity=args.partition == "test",
        )
        loader = DataLoader(dataset, batch_size=None)
    else:
        expected_cache = checkpoint.get("compatibility_hashes", {}).get("feature_cache")
        if expected_cache and expected_cache != "raw_feature_fallback":
            raise RuntimeError("checkpoint 使用缓存训练，评估不得静默改用 raw feature fallback")
        resolver.load_assignments()
        dataset = PartitionFeatureDataset(
            dataset_path,
            resolver,
            args.partition,
            architecture,
            molecule_cfg,
            protein_cfg,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            collate_fn=graph_collate
            if architecture == "m3_molecular_gnn_protein_cnn"
            else None,
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    truth: list[float] = []
    prediction: list[float] = []
    truth_class: list[int] = []
    prediction_class: list[int] = []
    forward_regression: list[float] = []
    reverse_regression: list[float] = []
    forward_probability: list[np.ndarray] = []
    reverse_probability: list[np.ndarray] = []
    protein_indices: list[int] = []
    saw_batch_without_protein_index = False
    model.eval()
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            forward = model(batch)
            reverse = model(reverse_batch(batch))
            delta = batch["delta"].float()
            truth.extend(delta.cpu().tolist())
            prediction.extend(forward.regression.cpu().tolist())
            labels = batch.get("class_label")
            truth_class.extend(
                (class_indices(delta) if labels is None else labels.long()).cpu().tolist()
            )
            prediction_class.extend(forward.logits.argmax(dim=-1).cpu().tolist())
            forward_regression.extend(forward.regression.cpu().tolist())
            reverse_regression.extend(reverse.regression.cpu().tolist())
            forward_probability.append(forward.probabilities.cpu().numpy())
            reverse_probability.append(reverse.probabilities.cpu().numpy())
            if "protein_index" in batch:
                protein_indices.extend(batch["protein_index"].cpu().tolist())
            else:
                saw_batch_without_protein_index = True
    if not forward_probability:
        raise RuntimeError("评估 partition 没有样本")
    regression_truth_array = np.asarray(truth, dtype=np.float32)
    regression_prediction_array = np.asarray(prediction, dtype=np.float32)
    reverse_regression_array = np.asarray(reverse_regression, dtype=np.float32)
    class_truth_array = np.asarray(truth_class, dtype=np.int8)
    forward_probability_array = np.concatenate(forward_probability).astype(np.float32)
    reverse_probability_array = np.concatenate(reverse_probability).astype(np.float32)
    protein_index_array: np.ndarray | None = None
    sequence_hash_array: np.ndarray | None = None
    sequence_cluster_array: np.ndarray | None = None
    if protein_indices:
        if saw_batch_without_protein_index or len(protein_indices) != len(regression_truth_array):
            raise RuntimeError("评估 batch 的 protein_index 覆盖不完整")
        if cache_manifest is None:
            raise RuntimeError("存在 protein_index 但缺少 cache manifest，无法审计映射")
        protein_index_array = np.asarray(protein_indices, dtype=np.int32)
        sequence_hash_array, sequence_cluster_array = map_protein_indices_to_sequence_clusters(
            protein_index_array, cache_manifest, resolver.manifest
        )
    sequence_group_split = resolver.split_id in {
        "sequence_cluster_holdout",
        "double_cold_sequence_scaffold",
    }
    classification = classification_metrics(truth_class, prediction_class)
    classification["probability_metrics"] = probabilistic_classification_metrics(
        class_truth_array, forward_probability_array, ece_bins=args.ece_bins
    )
    metrics: dict[str, Any] = {
        "regression": regression_metrics(truth, prediction),
        "classification": classification,
        "prediction_distribution": {
            "forward": prediction_distribution(
                regression_prediction_array, forward_probability_array
            ),
            "reverse_raw": prediction_distribution(
                reverse_regression_array, reverse_probability_array
            ),
            "reverse_aligned_to_forward_direction": prediction_distribution(
                -reverse_regression_array, reverse_probability_array[:, [2, 1, 0]]
            ),
        },
    }
    metrics["directional_consistency"] = antisymmetry_metrics(
        forward_regression,
        reverse_regression,
        forward_probability_array,
        reverse_probability_array,
    )
    if args.bootstrap_resamples:
        confidence = config["evaluation"]["confidence_interval"]
        requested_unit = args.bootstrap_unit
        resolved_unit = (
            "sequence_cluster"
            if requested_unit == "auto" and sequence_group_split
            else "row"
            if requested_unit == "auto"
            else requested_unit
        )
        bootstrap_groups = None
        if resolved_unit == "sequence_cluster":
            if sequence_cluster_array is None:
                raise RuntimeError(
                    "sequence split 的主结果 bootstrap 必须使用冻结 sequence_cluster；"
                    "当前评估无法映射，拒绝静默退化为 row bootstrap"
                )
            bootstrap_groups = sequence_cluster_array
        metrics["bootstrap_confidence_intervals"] = bootstrap_confidence_intervals(
            regression_truth_array,
            regression_prediction_array,
            class_truth_array,
            forward_probability_array,
            resamples=args.bootstrap_resamples,
            confidence_level=float(confidence["level"]),
            seed=args.bootstrap_seed,
            groups=bootstrap_groups,
        )
        metrics["bootstrap_confidence_intervals"]["requested_unit"] = requested_unit
        metrics["bootstrap_confidence_intervals"]["resolved_unit"] = resolved_unit
        if resolved_unit == "row":
            metrics["bootstrap_confidence_intervals"]["warning_zh"] = (
                f"split={resolver.split_id} 未自动声明可从当前缓存恢复其冻结 group key；"
                "本次明确使用 row bootstrap，不代表 group-aware 主结果。"
            )
    prediction_artifact = None
    if args.predictions_output:
        if sequence_group_split and sequence_cluster_array is None:
            raise RuntimeError(
                "sequence split 的行级预测必须写入冻结 sequence_cluster；"
                "当前无可审计映射，拒绝输出不完整主结果"
            )
        write_prediction_parquet(
            args.predictions_output,
            regression_truth=regression_truth_array,
            regression_prediction=regression_prediction_array,
            reverse_regression=reverse_regression_array,
            class_truth=class_truth_array,
            forward_probability=forward_probability_array,
            reverse_probability=reverse_probability_array,
            protein_index=protein_index_array,
            protein_sequence_sha256=sequence_hash_array,
            sequence_cluster=sequence_cluster_array,
        )
        prediction_artifact = {
            "path": str(args.predictions_output.resolve()),
            "sha256": sha256_file(args.predictions_output),
            "rows": len(regression_truth_array),
            "identity_limitation_zh": (
                "已保存 protein_index、sequence SHA256 与冻结 sequence_cluster；"
                "缓存未保存 model_row_id，evaluation_order_index 仅用于本次文件内对齐。"
            ),
        }
    metrics["audit"] = {
        "partition": args.partition,
        "split_id": resolver.split_id,
        "split_manifest_sha256": resolver.sha256,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "feature_cache": str(cache_directory.resolve()) if use_cache else None,
        "raw_feature_fallback": not use_cache,
        "checkpoint_model_metadata": model_metadata,
        "prediction_artifact": prediction_artifact,
        "sequence_cluster_mapping": {
            "available": sequence_cluster_array is not None,
            "unique_sequence_count": int(len(set(sequence_hash_array.tolist())))
            if sequence_hash_array is not None
            else 0,
            "unique_cluster_count": int(len(set(sequence_cluster_array.tolist())))
            if sequence_cluster_array is not None
            else 0,
            "source": resolver.manifest.get("sequence_clusters"),
        },
        "test_used_for_model_or_hyperparameter_selection": False,
        "selection_policy": "validation_only; test metrics are final frozen reporting only",
        "warning_zh": "test 仅可在最终候选冻结后运行一次；脚本不会据此修改超参数。",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def _assert_test_cli_matches_frozen_candidate(args: argparse.Namespace) -> None:
    """关闭“候选 A 授权、候选 B 评估”的参数替换通道。"""
    manifest = json.loads(args.frozen_candidate_manifest.read_text(encoding="utf-8"))
    expected_paths = {
        "checkpoint": Path(manifest["checkpoint"]["path"]).resolve(),
        "split_manifest": Path(manifest["split_manifest"]["path"]).resolve(),
        "config": Path(manifest["config"]["path"]).resolve(),
        "feature_cache": Path(manifest["feature_cache_manifest"]["path"]).resolve().parent,
    }
    expected_hashes = {
        "checkpoint": manifest["checkpoint"].get("sha256"),
        "split_manifest": manifest["split_manifest"].get("sha256"),
        "config": manifest["config"].get("sha256"),
        "feature_cache": manifest["feature_cache_manifest"].get("sha256"),
    }
    if args.feature_cache is None:
        raise RuntimeError("test 必须显式提供冻结候选绑定的 --feature-cache")
    observed_paths = {
        "checkpoint": args.checkpoint.resolve(),
        "split_manifest": args.split_manifest.resolve(),
        "config": args.config.resolve(),
        "feature_cache": args.feature_cache.resolve(),
    }
    mismatches = {
        field: {"expected": str(expected_paths[field]), "observed": str(observed)}
        for field, observed in observed_paths.items()
        if observed != expected_paths[field]
    }
    if mismatches:
        raise RuntimeError(
            "test CLI 与冻结候选资产不一致，拒绝候选替换："
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )
    observed_files = {
        "checkpoint": observed_paths["checkpoint"],
        "split_manifest": observed_paths["split_manifest"],
        "config": observed_paths["config"],
        "feature_cache": observed_paths["feature_cache"] / "manifest.json",
    }
    hash_mismatches: dict[str, dict[str, str | None]] = {}
    for field, path in observed_files.items():
        observed_hash = sha256_file(path)
        if not expected_hashes[field] or observed_hash != expected_hashes[field]:
            hash_mismatches[field] = {
                "expected": expected_hashes[field],
                "observed": observed_hash,
            }
    if hash_mismatches:
        raise RuntimeError(
            "test CLI 资产路径虽相同但实时字节哈希不一致，拒绝 TOCTOU/同路径替换："
            + json.dumps(hash_mismatches, ensure_ascii=False, sort_keys=True)
        )


def _verify_frozen_cache_payloads(cache_directory: Path) -> dict[str, Any]:
    """在消费 test 授权前复核全部缓存 payload；迭代器还会在打开时二次复核。"""
    cache_root = cache_directory.resolve()
    manifest_path = cache_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = [manifest.get("protein_features", {})]
    for partition in ("train", "validation", "test"):
        records.extend(manifest.get("shards", {}).get(partition, []))
    if not records or any(not record.get("path") or not record.get("sha256") for record in records):
        raise RuntimeError("冻结 cache manifest 缺少 protein/shard 路径或 SHA256")
    failures: list[dict[str, str]] = []
    for record in records:
        path = (cache_root / str(record["path"])).resolve()
        try:
            path.relative_to(cache_root)
        except ValueError as exc:
            raise RuntimeError(f"冻结 cache payload 路径越界：{record['path']}") from exc
        observed = sha256_file(path)
        if observed != record["sha256"]:
            failures.append(
                {"path": str(path), "expected": str(record["sha256"]), "observed": observed}
            )
    if failures:
        raise RuntimeError(
            "冻结 cache payload 在 audit 后发生漂移："
            + json.dumps(failures[:10], ensure_ascii=False, sort_keys=True)
        )
    payload_contract = [
        {"path": str(record["path"]), "sha256": str(record["sha256"])}
        for record in records
    ]
    return {
        "verified_file_count": len(records),
        "manifest_sha256": sha256_file(manifest_path),
        "payload_set_sha256": hashlib.sha256(
            json.dumps(
                payload_contract, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest(),
    }


def main() -> None:
    args = parse_args()
    if args.partition != "test":
        if args.frozen_candidate_manifest is not None or args.test_authorization is not None:
            raise RuntimeError("validation 评估不得消费 test 一次性授权")
        _run_evaluation(args)
        return
    if args.frozen_candidate_manifest is None or args.test_authorization is None:
        raise RuntimeError(
            "test 评估必须同时提供 --frozen-candidate-manifest 与 --test-authorization"
        )
    _assert_test_cli_matches_frozen_candidate(args)
    cache_preflight = _verify_frozen_cache_payloads(args.feature_cache.resolve())
    try:
        start_test_evaluation(
            frozen_manifest_path=args.frozen_candidate_manifest,
            authorization_path=args.test_authorization,
            preflight_evidence={"feature_cache_payloads": cache_preflight},
        )
        # 授权消费后、加载模型前再验一次四项顶层资产；cache payload 在逐文件打开时再验。
        _assert_test_cli_matches_frozen_candidate(args)
        _run_evaluation(args)
    except BaseException as exc:
        try:
            fail_test_evaluation(
                frozen_manifest_path=args.frozen_candidate_manifest,
                authorization_path=args.test_authorization,
                error_zh=f"test 评估失败：{type(exc).__name__}: {exc}",
            )
        except (ModelLifecycleError, OSError):
            pass
        raise
    complete_test_evaluation(
        frozen_manifest_path=args.frozen_candidate_manifest,
        authorization_path=args.test_authorization,
        result_path=args.output,
    )


if __name__ == "__main__":
    main()
