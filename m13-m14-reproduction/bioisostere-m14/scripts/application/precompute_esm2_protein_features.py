#!/usr/bin/env python3
"""为冻结 base cache 的全部蛋白生成完整序列 ESM-2 表征。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from bioisostere_pipeline.modeling.data import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预计算冻结 ESM-2 全序列表征")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--window-size", type=int, default=1022)
    parser.add_argument("--window-overlap", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def file_tree_hash(root: Path) -> tuple[str, list[dict[str, object]]]:
    records = []
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = str(path.relative_to(root))
        value = sha256_file(path)
        records.append({"path": relative, "size_bytes": path.stat().st_size, "sha256": value})
        digest.update(relative.encode())
        digest.update(value.encode())
    return digest.hexdigest(), records


def windows(sequence: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("window-size/overlap 非法")
    if len(sequence) <= size:
        return [sequence]
    starts = list(range(0, len(sequence) - size + 1, size - overlap))
    final = len(sequence) - size
    if starts[-1] != final:
        starts.append(final)
    return [sequence[start : start + size] for start in starts]


def main() -> None:
    args = parse_args()
    from transformers import AutoModel, AutoTokenizer

    base_manifest_path = args.base_cache / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    expected_hashes = list(base_manifest["protein_sequence_sha256_by_index"])
    sequences: dict[str, str] = {}
    parquet = pq.ParquetFile(args.dataset)
    for batch in parquet.iter_batches(
        batch_size=65_536, columns=["sequence_sha256", "protein_sequence"]
    ):
        hashes = batch.column(0).to_pylist()
        values = batch.column(1).to_pylist()
        for sequence_hash, sequence in zip(hashes, values):
            key, value = str(sequence_hash), "".join(str(sequence).upper().split())
            if key in sequences and sequences[key] != value:
                raise RuntimeError("sequence SHA 对应多个序列")
            sequences[key] = value
        if len(sequences) == len(expected_hashes):
            break
    missing = set(expected_hashes) - set(sequences)
    if missing:
        raise RuntimeError(f"缺少 {len(missing)} 条冻结蛋白序列")

    work: list[tuple[int, str]] = []
    for protein_index, key in enumerate(expected_hashes):
        work.extend((protein_index, item) for item in windows(
            sequences[key], args.window_size, args.window_overlap
        ))
    work.sort(key=lambda item: len(item[1]), reverse=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    device = torch.device(args.device)
    model.to(device)
    hidden_dim = int(model.config.hidden_size)
    sums = torch.zeros((len(expected_hashes), hidden_dim), dtype=torch.float64)
    maxima = torch.full((len(expected_hashes), hidden_dim), -torch.inf, dtype=torch.float32)
    counts = torch.zeros(len(expected_hashes), dtype=torch.int64)
    with torch.inference_mode():
        for start in range(0, len(work), args.batch_size):
            chunk = work[start : start + args.batch_size]
            encoded = tokenizer(
                [sequence for _, sequence in chunk],
                return_tensors="pt",
                padding=True,
                add_special_tokens=True,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden = model(**encoded).last_hidden_state.float()
            for local_index, (protein_index, sequence) in enumerate(chunk):
                residues = hidden[local_index, 1 : 1 + len(sequence)].cpu()
                sums[protein_index] += residues.double().sum(dim=0)
                maxima[protein_index] = torch.maximum(maxima[protein_index], residues.amax(dim=0))
                counts[protein_index] += len(sequence)
    if (counts == 0).any() or not torch.isfinite(maxima).all():
        raise RuntimeError("ESM-2 聚合产生空或非有限表征")
    means = (sums / counts[:, None]).float()
    log_length = torch.log1p(
        torch.tensor([len(sequences[key]) for key in expected_hashes], dtype=torch.float32)
    )[:, None]
    features = torch.cat([means, maxima, log_length], dim=1).half()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "sequence_sha256_by_index": expected_hashes}, args.output)
    model_tree_sha, model_files = file_tree_hash(args.model)
    manifest = {
        "schema_version": "1.0.0",
        "method": "esm2_last_hidden_full_sequence_overlapping_windows_mean_max_log_length",
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256_file(args.dataset),
        "base_cache_manifest": str(base_manifest_path.resolve()),
        "base_cache_manifest_sha256": sha256_file(base_manifest_path),
        "protein_count": len(expected_hashes),
        "feature_dimension": int(features.shape[1]),
        "storage_dtype": "float16",
        "window_size": args.window_size,
        "window_overlap": args.window_overlap,
        "model_directory": str(args.model.resolve()),
        "model_tree_sha256": model_tree_sha,
        "model_files": model_files,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
