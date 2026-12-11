#!/usr/bin/env python3
"""从冻结 v1.2 base/edit/ESM 缓存构建 train+validation 表格模型缓存。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bioisostere_pipeline.modeling.tabular_features import (  # noqa: E402
    TabularFeatureConfig,
    build_protein_table,
    build_tabular_features,
    canonical_sha256,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 LightGBM/TabPFN 联合表格特征缓存")
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--edit-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--molecule-projection-dim", type=int, default=64)
    parser.add_argument("--fragment-projection-dim", type=int, default=16)
    parser.add_argument("--esm-projection-dim", type=int, default=96)
    parser.add_argument("--kmer-projection-dim", type=int, default=64)
    parser.add_argument("--projection-seed", type=int, default=20260801)
    parser.add_argument(
        "--partitions", nargs="+", choices=("train", "validation"), default=("train", "validation")
    )
    return parser.parse_args()


def _load_tensor_mapping(path: Path) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return {
        key: value.numpy() if isinstance(value, torch.Tensor) else value
        for key, value in payload.items()
    }


def main() -> None:
    args = parse_args()
    base_manifest_path = args.base_cache / "manifest.json"
    edit_manifest_path = args.edit_cache / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    edit_manifest = json.loads(edit_manifest_path.read_text(encoding="utf-8"))
    if base_manifest.get("schema_version") != "1.2.0":
        raise RuntimeError("表格正式缓存必须使用 v1.2 base cache")
    for field in ("dataset_sha256", "split_manifest_sha256", "partition_rows"):
        if base_manifest[field] != edit_manifest[field]:
            raise RuntimeError(f"base/edit cache 字段不一致：{field}")
    if edit_manifest.get("test_labels_read") is not False:
        raise RuntimeError("edit cache 未声明 test_labels_read=false")
    if "test" in args.partitions:
        raise RuntimeError("表格开发缓存禁止构建 test partition")
    if args.output_dir.exists():
        manifest = args.output_dir / "manifest.json"
        if manifest.is_file():
            print(manifest.read_text(encoding="utf-8"))
            return
        raise RuntimeError("输出目录已存在但没有完整 manifest")

    config = TabularFeatureConfig(
        molecule_projection_dim=args.molecule_projection_dim,
        fragment_projection_dim=args.fragment_projection_dim,
        esm_projection_dim=args.esm_projection_dim,
        kmer_projection_dim=args.kmer_projection_dim,
        projection_seed=args.projection_seed,
    )
    proteins_path = args.base_cache / base_manifest["protein_features"]["path"]
    if sha256_file(proteins_path) != base_manifest["protein_features"]["sha256"]:
        raise RuntimeError("base protein cache SHA-256 漂移")
    proteins = _load_tensor_mapping(proteins_path)
    esm_path = Path(edit_manifest["esm_features"])
    if sha256_file(esm_path) != edit_manifest["esm_features_sha256"]:
        raise RuntimeError("ESM 特征 SHA-256 漂移")
    esm_payload = _load_tensor_mapping(esm_path)
    expected_hashes = base_manifest["protein_sequence_sha256_by_index"]
    if list(esm_payload["sequence_sha256_by_index"]) != list(expected_hashes):
        raise RuntimeError("ESM/base 蛋白索引顺序不一致")
    protein_table, protein_metadata = build_protein_table(
        kmer=proteins["kmer"],
        tokens=proteins["tokens"],
        lengths=proteins["length"],
        esm=esm_payload["features"],
        config=config,
    )

    temporary = args.output_dir.parent / f".{args.output_dir.name}.building"
    temporary.mkdir(parents=True, exist_ok=False)
    outputs: dict[str, dict[str, object]] = {}
    feature_specification: dict[str, object] | None = None
    try:
        for partition in args.partitions:
            rows = int(base_manifest["partition_rows"][partition])
            base_shards = base_manifest["shards"][partition]
            edit_shards = edit_manifest["shards"][partition]
            if len(base_shards) != len(edit_shards):
                raise RuntimeError(f"{partition} base/edit shard 数不一致")
            first_base = _load_tensor_mapping(args.base_cache / base_shards[0]["path"])
            first_edit = _load_tensor_mapping(args.edit_cache / edit_shards[0]["path"])
            first_features, current_spec = build_tabular_features(
                first_base, first_edit, protein_table, config
            )
            if feature_specification is None:
                feature_specification = current_spec
            elif feature_specification != current_spec:
                raise RuntimeError("不同 partition 的特征 spec 不一致")
            dimension = int(current_spec["dimension"])
            feature_path = temporary / f"{partition}_features.npy"
            delta_path = temporary / f"{partition}_delta.npy"
            class_path = temporary / f"{partition}_class.npy"
            protein_index_path = temporary / f"{partition}_protein_index.npy"
            features = np.lib.format.open_memmap(
                feature_path, mode="w+", dtype=np.float32, shape=(rows, dimension)
            )
            deltas = np.lib.format.open_memmap(delta_path, mode="w+", dtype=np.float32, shape=(rows,))
            classes = np.lib.format.open_memmap(class_path, mode="w+", dtype=np.int8, shape=(rows,))
            protein_indices = np.lib.format.open_memmap(
                protein_index_path, mode="w+", dtype=np.int32, shape=(rows,)
            )
            offset = 0
            started = time.monotonic()
            for shard_index, (base_record, edit_record) in enumerate(zip(base_shards, edit_shards)):
                if base_record["sha256"] != sha256_file(args.base_cache / base_record["path"]):
                    raise RuntimeError(f"base shard SHA 漂移：{base_record['path']}")
                if edit_record["sha256"] != sha256_file(args.edit_cache / edit_record["path"]):
                    raise RuntimeError(f"edit shard SHA 漂移：{edit_record['path']}")
                base = first_base if shard_index == 0 else _load_tensor_mapping(
                    args.base_cache / base_record["path"]
                )
                edit = first_edit if shard_index == 0 else _load_tensor_mapping(
                    args.edit_cache / edit_record["path"]
                )
                shard_features = first_features if shard_index == 0 else build_tabular_features(
                    base, edit, protein_table, config
                )[0]
                count = len(shard_features)
                if count != int(base_record["rows"]) or count != int(edit_record["rows"]):
                    raise RuntimeError("base/edit/tabular shard 行数不一致")
                target = slice(offset, offset + count)
                features[target] = shard_features
                deltas[target] = base["delta"]
                classes[target] = base["class_label"]
                protein_indices[target] = base["protein_index"]
                offset += count
            if offset != rows:
                raise RuntimeError(f"{partition} 行数不完整：{offset}!={rows}")
            for array in (features, deltas, classes, protein_indices):
                array.flush()
            elapsed = time.monotonic() - started
            outputs[partition] = {
                "rows": rows,
                "seconds": elapsed,
                "rows_per_second": rows / elapsed,
                "features": feature_path.name,
                "features_sha256": sha256_file(feature_path),
                "delta": delta_path.name,
                "delta_sha256": sha256_file(delta_path),
                "class": class_path.name,
                "class_sha256": sha256_file(class_path),
                "protein_index": protein_index_path.name,
                "protein_index_sha256": sha256_file(protein_index_path),
            }
        assert feature_specification is not None
        manifest = {
            "schema_version": "1.0.0",
            "method": "direction_reversible_molecule_local_edit_full_sequence_tabular_projection",
            "dataset_sha256": base_manifest["dataset_sha256"],
            "split_manifest_sha256": base_manifest["split_manifest_sha256"],
            "base_cache_manifest": str(base_manifest_path.resolve()),
            "base_cache_manifest_sha256": sha256_file(base_manifest_path),
            "edit_cache_manifest": str(edit_manifest_path.resolve()),
            "edit_cache_manifest_sha256": sha256_file(edit_manifest_path),
            "esm_features_sha256": edit_manifest["esm_features_sha256"],
            "feature_config": config.to_dict(),
            "feature_config_sha256": canonical_sha256(config.to_dict()),
            "protein_metadata": protein_metadata,
            "feature_specification": feature_specification,
            "partitions": outputs,
            "test_partition_opened": False,
            "test_labels_read": False,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(args.output_dir)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    except BaseException:
        # 保留 .building 目录用于诊断；完整目录只在全部哈希写完后原子出现。
        raise


if __name__ == "__main__":
    main()
