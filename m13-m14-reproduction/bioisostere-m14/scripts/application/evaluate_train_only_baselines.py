#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.hybrid_baselines import (
    CLASS_TO_INDEX,
    LOOKUP_KINDS,
    GlobalPrior,
    TrainOnlyLookup,
    evaluate_baseline,
    required_columns,
)


LABEL_COLUMNS = ("delta_pactivity", "model_activity_class")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="在冻结 sequence-cluster validation 上评价严格 train-only 统计基线"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/processed/application/modeling/protein_pair_dataset.parquet"),
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path(
            "data/processed/application/splits/sequence_cluster_holdout/manifest.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/application/modeling/baselines/sequence_cluster_holdout"),
    )
    parser.add_argument("--batch-rows", type=int, default=65_536)
    parser.add_argument("--replacement-strength", type=float, default=20.0)
    parser.add_argument("--context-strength", type=float, default=10.0)
    parser.add_argument("--compound-strength", type=float, default=20.0)
    return parser.parse_args()


def load_partition_sequence_hashes(manifest: dict[str, Any]) -> dict[str, set[str]]:
    if manifest.get("status") != "passed":
        raise RuntimeError("split manifest 未通过")
    if manifest.get("split_id") != "sequence_cluster_holdout":
        raise RuntimeError("本脚本只接受 sequence_cluster_holdout")
    if not manifest.get("leakage_audit", {}).get("entity_zero_overlap"):
        raise RuntimeError("split manifest 未通过 sequence cluster 零重叠门禁")
    assignments = {
        str(row["group_key"]): str(row["partition"])
        for row in pq.read_table(manifest["group_assignments"]).to_pylist()
    }
    result = {"train": set(), "validation": set(), "test": set()}
    for row in pq.read_table(manifest["sequence_clusters"]).to_pylist():
        sequence_hash = str(row["sequence_sha256"])
        cluster = str(row["sequence_cluster"])
        result[assignments[cluster]].add(sequence_hash)
    if any(not result[name] for name in result):
        raise RuntimeError("至少一个 partition 没有序列")
    if any(result[left] & result[right] for left in result for right in result if left < right):
        raise RuntimeError("序列哈希跨 partition 重叠")
    return result


def iter_partition_rows(
    dataset: Path,
    *,
    sequence_hashes: set[str],
    columns: Iterable[str],
    batch_rows: int,
) -> Iterator[dict[str, Any]]:
    """Apply a dataset-level sequence predicate before returning any labels."""
    requested = tuple(dict.fromkeys(("sequence_sha256", *columns)))
    predicate = ds.field("sequence_sha256").isin(sorted(sequence_hashes))
    scanner = ds.dataset(dataset, format="parquet").scanner(
        columns=list(requested),
        filter=predicate,
        batch_size=batch_rows,
        use_threads=True,
    )
    for batch in scanner.to_batches():
        # Dataset scanner only returns rows in the requested partition.  In
        # particular no excluded/test label is exposed to this program.
        yield from batch.to_pylist()


def train_lookup(
    dataset: Path,
    *,
    kind: str,
    train_hashes: set[str],
    batch_rows: int,
    fit_global: bool,
) -> tuple[TrainOnlyLookup, GlobalPrior | None, dict[str, Any]]:
    started = time.monotonic()
    model = TrainOnlyLookup(kind)
    count = 0
    delta_sum = 0.0
    classes = np.zeros(3, dtype=np.int64)
    columns = (*required_columns(kind), *LABEL_COLUMNS)
    for row in iter_partition_rows(
        dataset, sequence_hashes=train_hashes, columns=columns, batch_rows=batch_rows
    ):
        model.update(row)
        if fit_global:
            count += 1
            delta_sum += float(row["delta_pactivity"])
            classes[CLASS_TO_INDEX[str(row["model_activity_class"])]] += 1
    elapsed = time.monotonic() - started
    prior = None
    if fit_global:
        if count == 0:
            raise RuntimeError("训练集为空")
        prior = GlobalPrior(count, delta_sum / count, classes.astype(float) / count)
    return model, prior, {
        "train_rows": model.rows_seen,
        "lookup_keys": len(model.statistics),
        "seconds": elapsed,
        "rows_per_second": model.rows_seen / elapsed,
    }


def evaluate_lookup(
    dataset: Path,
    *,
    kind: str,
    model: TrainOnlyLookup,
    prior: GlobalPrior,
    validation_hashes: set[str],
    batch_rows: int,
    capture_truth: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    started = time.monotonic()
    truth_delta: list[float] = []
    truth_class: list[int] = []
    raw_delta: list[float] = []
    raw_probability: list[np.ndarray] = []
    counts: list[int] = []
    columns = (*required_columns(kind), *LABEL_COLUMNS)
    for row in iter_partition_rows(
        dataset,
        sequence_hashes=validation_hashes,
        columns=columns,
        batch_rows=batch_rows,
    ):
        prediction = model.predict(row)
        if prediction is None:
            counts.append(0)
            raw_delta.append(0.0)
            raw_probability.append(np.zeros(3, dtype=np.float64))
        else:
            counts.append(prediction.count)
            raw_delta.append(prediction.delta)
            raw_probability.append(prediction.probabilities)
        if capture_truth:
            truth_delta.append(float(row["delta_pactivity"]))
            truth_class.append(CLASS_TO_INDEX[str(row["model_activity_class"])])
    elapsed = time.monotonic() - started
    result = {
        "count": np.asarray(counts, dtype=np.int32),
        "raw_delta": np.asarray(raw_delta, dtype=np.float32),
        "raw_probability": np.asarray(raw_probability, dtype=np.float32),
    }
    if capture_truth:
        result["truth_delta"] = np.asarray(truth_delta, dtype=np.float32)
        result["truth_class"] = np.asarray(truth_class, dtype=np.int8)
    return result, {
        "validation_rows": len(counts),
        "seconds": elapsed,
        "rows_per_second": len(counts) / elapsed,
    }


def metric_for_lookup(
    data: dict[str, np.ndarray], truth_delta: np.ndarray, truth_class: np.ndarray, prior: GlobalPrior
) -> dict[str, Any]:
    covered = data["count"] > 0
    delta = np.where(covered, data["raw_delta"], prior.delta)
    probability = np.where(
        covered[:, None], data["raw_probability"], prior.probabilities[None, :]
    )
    return evaluate_baseline(truth_delta, truth_class, delta, probability, covered)


def hierarchical_arrays(
    compound: dict[str, np.ndarray],
    replacement: dict[str, np.ndarray],
    context: dict[str, np.ndarray],
    prior: GlobalPrior,
    *,
    replacement_strength: float,
    context_strength: float,
    compound_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rep_count = replacement["count"].astype(np.float64)
    rep_denominator = rep_count + replacement_strength
    rep_delta = (
        rep_count * replacement["raw_delta"] + replacement_strength * prior.delta
    ) / rep_denominator
    rep_probability = (
        rep_count[:, None] * replacement["raw_probability"]
        + replacement_strength * prior.probabilities[None, :]
    ) / rep_denominator[:, None]

    context_count = context["count"].astype(np.float64)
    context_denominator = context_count + context_strength
    context_delta = (
        context_count * context["raw_delta"] + context_strength * rep_delta
    ) / context_denominator
    context_probability = (
        context_count[:, None] * context["raw_probability"]
        + context_strength * rep_probability
    ) / context_denominator[:, None]

    compound_count = compound["count"].astype(np.float64)
    compound_denominator = compound_count + compound_strength
    compound_delta = (
        compound_count * compound["raw_delta"] + compound_strength * prior.delta
    ) / compound_denominator
    compound_probability = (
        compound_count[:, None] * compound["raw_probability"]
        + compound_strength * prior.probabilities[None, :]
    ) / compound_denominator[:, None]

    context_weight = np.where(
        context_count > 0,
        context_count / context_denominator,
        np.where(
            rep_count > 0,
            rep_count / rep_denominator,
            0.0,
        ),
    )
    compound_weight = np.where(
        compound_count > 0, compound_count / compound_denominator, 0.0
    )
    total_weight = context_weight + compound_weight
    covered = total_weight > 0
    safe_total = np.where(covered, total_weight, 1.0)
    delta = (
        context_weight * context_delta + compound_weight * compound_delta
    ) / safe_total
    probability = (
        context_weight[:, None] * context_probability
        + compound_weight[:, None] * compound_probability
    ) / safe_total[:, None]
    delta = np.where(covered, delta, prior.delta)
    probability = np.where(covered[:, None], probability, prior.probabilities[None, :])
    return delta, probability, covered


def _short_metrics(result: dict[str, Any] | None) -> str:
    if result is None:
        return "无覆盖样本"
    reg = result["regression"]
    cls = result["classification"]
    return (
        f"R²={reg['r2']:.4f}，MAE={reg['mae']:.4f}，"
        f"accuracy={cls['accuracy']:.4f}，macro-F1={cls['macro_f1']:.4f}，"
        f"MCC={cls['mcc']:.4f}"
    )


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "metrics.json"
    json_path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    lines = [
        "# 严格 train-only 统计／混合基线",
        "",
        "> 这些结果是历史键查表（lookup）与层级收缩基线，不是未知化学空间的泛化模型。",
        "> 全程仅用 train 标签拟合，只在 validation 评价；test 未评价、未输出预测。",
        "",
        "## 数据契约",
        "",
        f"- split：`{report['split_id']}`",
        f"- train / validation：{report['partition_rows']['train']:,} / {report['partition_rows']['validation']:,}",
        f"- test：未访问标签、未评价（清单中 {report['partition_rows']['test']:,} 行）",
        f"- 数据 SHA-256：`{report['dataset_sha256']}`",
        f"- split manifest SHA-256：`{report['split_manifest_sha256']}`",
        "",
        "## 验证集结果",
        "",
        "| 基线 | 覆盖率 | Overall | Covered-only |",
        "|---|---:|---|---|",
    ]
    for name, result in report["baselines"].items():
        lines.append(
            f"| {name} | {result['coverage']:.2%} | {_short_metrics(result['overall'])} | {_short_metrics(result['covered_only'])} |"
        )
    lines.extend(
        [
            "",
            "## 结构冗余诊断",
            "",
            f"- compound-pair 与 context+replacement 的逐行验证预测完全相同：{report['validation_lookup_equivalence']['compound_pair_equals_context_replacement']}。",
            f"- {report['validation_lookup_equivalence']['interpretation_zh']}",
            "",
            "## 解释边界",
            "",
            "- `global_prior` 是训练集均值／多数类下限。",
            "- 三个单键结果在未覆盖验证样本上回退到全局先验；`covered-only` 才是查表命中部分的表现。",
            "- `hierarchical_shrinkage` 按 context+replacement → replacement → global 收缩，并与 compound-pair 路径按支持度融合。",
            "- 序列簇严格不重叠不等于化学实体冷启动；compound-pair 的高覆盖表现尤其代表跨靶点序列簇的历史查表能力，不应冒充 de novo 泛化。",
            "- test 保持封存，模型选择和超参数调整只能使用 validation。",
            "",
            "## 吞吐",
            "",
        ]
    )
    for name, value in report["throughput"].items():
        lines.append(
            f"- {name}：训练 {value['train']['rows_per_second']:,.0f} rows/s；验证 {value['validation']['rows_per_second']:,.0f} rows/s。"
        )
    (output_dir / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main() -> int:
    args = parse_args()
    started = time.monotonic()
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    if Path(manifest["input_path"]).resolve() != args.dataset.resolve():
        raise RuntimeError("dataset 路径与冻结 split manifest 不一致")
    dataset_sha256 = sha256_file(args.dataset)
    if dataset_sha256 != manifest["input_sha256"]:
        raise RuntimeError("dataset SHA-256 与冻结 split manifest 不一致")
    hashes = load_partition_sequence_hashes(manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[str, np.ndarray]] = {}
    throughput: dict[str, Any] = {}
    prior: GlobalPrior | None = None
    truth_delta: np.ndarray | None = None
    truth_class: np.ndarray | None = None

    for index, kind in enumerate(LOOKUP_KINDS):
        print(f"[{index + 1}/{len(LOOKUP_KINDS)}] 拟合 {kind}", flush=True)
        model, fitted_prior, train_perf = train_lookup(
            args.dataset,
            kind=kind,
            train_hashes=hashes["train"],
            batch_rows=args.batch_rows,
            fit_global=index == 0,
        )
        if fitted_prior is not None:
            prior = fitted_prior
        assert prior is not None
        prediction, validation_perf = evaluate_lookup(
            args.dataset,
            kind=kind,
            model=model,
            prior=prior,
            validation_hashes=hashes["validation"],
            batch_rows=args.batch_rows,
            capture_truth=index == 0,
        )
        if index == 0:
            truth_delta = prediction.pop("truth_delta")
            truth_class = prediction.pop("truth_class")
        elif len(prediction["count"]) != len(truth_delta):
            raise RuntimeError("多轮 validation 扫描行数不一致")
        cached[kind] = prediction
        throughput[kind] = {"train": train_perf, "validation": validation_perf}
        np.savez_compressed(args.output_dir / f"{kind}_validation_lookup.npz", **prediction)
        del model
        gc.collect()

    assert prior is not None and truth_delta is not None and truth_class is not None
    all_rows = np.ones(len(truth_delta), dtype=bool)
    global_delta = np.full(len(truth_delta), prior.delta, dtype=np.float64)
    global_probability = np.broadcast_to(prior.probabilities, (len(truth_delta), 3))
    baselines: dict[str, Any] = {
        "global_prior": evaluate_baseline(
            truth_delta, truth_class, global_delta, global_probability, all_rows
        )
    }
    for kind in LOOKUP_KINDS:
        baselines[kind] = metric_for_lookup(cached[kind], truth_delta, truth_class, prior)

    hierarchical_delta, hierarchical_probability, hierarchical_covered = hierarchical_arrays(
        cached["undirected_compound_pair"],
        cached["undirected_replacement"],
        cached["context_replacement"],
        prior,
        replacement_strength=args.replacement_strength,
        context_strength=args.context_strength,
        compound_strength=args.compound_strength,
    )
    baselines["hierarchical_shrinkage"] = evaluate_baseline(
        truth_delta,
        truth_class,
        hierarchical_delta,
        hierarchical_probability,
        hierarchical_covered,
    )
    report = {
        "schema_version": "1.0.0",
        "method_type": "train_only_lookup_and_hierarchical_shrinkage_baselines",
        "warning_zh": "高覆盖表现是 lookup baseline，不代表未知化学空间泛化。",
        "split_id": manifest["split_id"],
        "partition_rows": manifest["partition_rows"],
        "test_policy": "test 标签未进入 Python、未评价、未生成预测",
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": dataset_sha256,
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "sequence_clustering": manifest.get("sequence_clustering"),
        "partition_sequence_hash_counts": {name: len(values) for name, values in hashes.items()},
        "global_prior": {
            "train_rows": prior.count,
            "mean_delta_pactivity": prior.delta,
            "class_probabilities": dict(zip(("decreased", "conserved", "increased"), prior.probabilities.tolist())),
        },
        "shrinkage_strengths": {
            "replacement": args.replacement_strength,
            "context_replacement": args.context_strength,
            "compound_pair": args.compound_strength,
        },
        "validation_lookup_equivalence": {
            "compound_pair_equals_context_replacement": all(
                np.array_equal(
                    cached["undirected_compound_pair"][name],
                    cached["context_replacement"][name],
                )
                for name in ("count", "raw_delta", "raw_probability")
            ),
            "interpretation_zh": "在当前 MMP 数据构造中，精确 context+replacement 对验证查询没有提供超出无向 compound-pair 的额外区分；两条基线不应被当作独立证据。",
        },
        "baselines": baselines,
        "throughput": throughput,
        "total_seconds": time.monotonic() - started,
        "argv": sys.argv,
    }
    write_report(args.output_dir, report)
    print(
        json.dumps(
            _json_safe(
                {
                    name: {"coverage": value["coverage"], "overall": value["overall"]}
                    for name, value in baselines.items()
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
