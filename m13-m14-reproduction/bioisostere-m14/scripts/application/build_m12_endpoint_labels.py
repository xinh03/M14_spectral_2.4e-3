#!/usr/bin/env python3
"""审计冻结 M12 三分区的五级标签，不改写任何 Parquet。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.endpoint_tasks import (
    ENDPOINT_NAMES,
    ORDINAL_FIVE_BOUNDARIES,
    ORDINAL_FIVE_CLASS_NAMES,
    ORDINAL_FIVE_SWAP_PERMUTATION,
    ordinal_five_classes,
)
from bioisostere_pipeline.modeling.m12_lifecycle import load_m12_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data/processed/application/m12/iid_dev_multiscenario_test/manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/application/modeling/m12_endpoint_audit",
    )
    args = parser.parse_args()
    manifest = load_m12_manifest(args.manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    report: dict[str, object] = {
        "schema_version": "1.0.0",
        "source_manifest": str(args.manifest.resolve()),
        "source_manifest_sha256": sha256_file(args.manifest),
        "data_mutation": False,
        "class_names": list(ORDINAL_FIVE_CLASS_NAMES),
        "boundaries": list(ORDINAL_FIVE_BOUNDARIES),
        "swap_permutation": list(ORDINAL_FIVE_SWAP_PERMUTATION),
        "partitions": {},
    }
    for partition in ("train_clean", "validation", "test"):
        artifact = manifest["artifacts"][partition]
        path = Path(artifact["path"])
        columns = pq.read_table(
            path,
            columns=["delta_pactivity", "standard_type", "four_class_conflict"],
        ).to_pydict()
        delta = np.asarray(columns["delta_pactivity"], dtype=np.float64)
        endpoint = np.asarray(
            [0 if str(value).upper() == "KI" else 1 for value in columns["standard_type"]],
            dtype=np.int64,
        )
        conflict = np.asarray(columns["four_class_conflict"], dtype=bool)
        labels = ordinal_five_classes(delta)
        partition_report: dict[str, object] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "rows": len(delta),
            "exact_zero_rows": int(np.sum(delta == 0)),
            "legacy_conflict_masked_rows": int(conflict.sum()),
            "class_counts": {
                name: int(np.sum(labels == index))
                for index, name in enumerate(ORDINAL_FIVE_CLASS_NAMES)
            },
            "endpoints": {},
        }
        for endpoint_index, endpoint_name in enumerate(ENDPOINT_NAMES):
            selected = endpoint == endpoint_index
            endpoint_counts = [int(np.sum(selected & (labels == index))) for index in range(5)]
            partition_report["endpoints"][endpoint_name] = {
                "rows": int(selected.sum()),
                "class_counts": dict(zip(ORDINAL_FIVE_CLASS_NAMES, endpoint_counts)),
                "legacy_conflict_masked_rows": int(np.sum(selected & conflict)),
            }
            for class_index, class_name in enumerate(ORDINAL_FIVE_CLASS_NAMES):
                rows.append(
                    {
                        "partition": partition,
                        "endpoint": endpoint_name,
                        "class_index": class_index,
                        "class_name": class_name,
                        "rows": endpoint_counts[class_index],
                    }
                )
        report["partitions"][partition] = partition_report
    # 结构恒等审计：任意非边界 Δ 的反向标签必须等于固定置换。
    probes = np.asarray([-2.0, -0.7, 0.0, 0.7, 2.0])
    forward = ordinal_five_classes(probes)
    reverse = ordinal_five_classes(-probes)
    expected = np.asarray(ORDINAL_FIVE_SWAP_PERMUTATION)[forward]
    if not np.array_equal(reverse, expected):
        raise RuntimeError("五级标签方向置换审计失败")
    report["directional_contract_verified"] = True

    json_path = output / "endpoint_label_audit.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = pa.Table.from_pylist(rows)
    parquet_path = output / "endpoint_class_counts.parquet"
    pq.write_table(table, parquet_path, compression="zstd")
    print(json.dumps({"report": str(json_path), "counts": str(parquet_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
