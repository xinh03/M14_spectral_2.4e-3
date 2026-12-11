#!/usr/bin/env python3
"""用官方 GraphMVP checkpoint 为 M7 支持/评价集缓存节点 token。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch_geometric.data import Batch
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.graphmvp_adapter import GraphMVPEncoder, smiles_to_graphmvp
from bioisostere_pipeline.modeling.m7_feature_cache import GraphMVPTokenCache
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now


class SmilesDataset(Dataset):
    def __init__(self, values: list[str]): self.values = values
    def __len__(self) -> int: return len(self.values)
    def __getitem__(self, index: int):
        value = self.values[index]
        return value, smiles_to_graphmvp(value)


def collate_graphs(items):
    return [item[0] for item in items], Batch.from_data_list([item[1] for item in items])


def main() -> None:
    parser = argparse.ArgumentParser(description="缓存 M7 GraphMVP token")
    parser.add_argument("--inputs", type=Path, nargs="+", default=[
        Path("data/processed/application/m7/support_sets/S100k.parquet"),
        Path("data/processed/application/m7/support_sets/inner_calibration.parquet"),
        Path("data/processed/application/m7/support_sets/inner_validation.parquet"),
    ])
    parser.add_argument("--checkpoint", type=Path, default=Path("third_party/checkpoints/graphmvp/pretraining_model.pth"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.lmdb"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GraphMVP token 缓存要求 CUDA；请在 CUDA_VISIBLE_DEVICES 下运行")
    device = torch.device("cuda:0")
    values: set[str] = set()
    inputs = []
    for path in args.inputs:
        resolved = path.resolve()
        table = pq.read_table(resolved, columns=["molecule_a_smiles", "molecule_b_smiles"])
        values.update(map(str, table["molecule_a_smiles"].to_pylist()))
        values.update(map(str, table["molecule_b_smiles"].to_pylist()))
        inputs.append({"path": str(resolved), "sha256": sha256_file(resolved), "rows": table.num_rows})
    smiles = sorted(values)
    loader = DataLoader(
        SmilesDataset(smiles), batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=collate_graphs, persistent_workers=args.workers > 0, pin_memory=True,
    )
    encoder = GraphMVPEncoder(args.checkpoint.resolve(), freeze=True).to(device).eval()
    started = time.time()
    output = args.output.resolve()
    with GraphMVPTokenCache(output, readonly=False) as cache, torch.inference_mode():
        for batch_index, (batch_smiles, graphs) in enumerate(loader):
            encoded = encoder(graphs.to(device))
            records = []
            for index, count in enumerate(encoded.atom_counts.tolist()):
                records.append((batch_smiles[index], encoded.tokens[index, :count]))
            cache.put_many(records)
            if batch_index % 50 == 0:
                print(json.dumps({"batch": batch_index, "cached": cache.count()}, ensure_ascii=False), flush=True)
        count = cache.count()
    if count != len(smiles):
        raise RuntimeError(f"GraphMVP cache 数量不一致：{count}!={len(smiles)}")
    manifest = {
        "schema_version": "1.0.0", "created_utc": utc_now(), "inputs": inputs,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_coverage": encoder.checkpoint_coverage, "output": str(output),
        "unique_smiles": len(smiles), "entries": count, "storage_dtype": "float16",
        "token_dimension": 300, "elapsed_seconds": time.time() - started,
        "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": str(device),
    }
    target = output.parent / "graphmvp_tokens.manifest.json"
    atomic_write_json(target, manifest)
    print(json.dumps({**manifest, "manifest": str(target), "manifest_sha256": sha256_file(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
