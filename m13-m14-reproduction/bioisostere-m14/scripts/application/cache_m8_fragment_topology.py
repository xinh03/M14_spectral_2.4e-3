#!/usr/bin/env python3
"""从冻结 M7 Parquet 确定性缓存 M8 bond topology 与 fragment atom mask。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import rdkit
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.m8_topology_cache import (
    M8_TOPOLOGY_CACHE_SCHEMA_VERSION,
    M8TopologyCache,
    derive_fragment_topology,
)


FROZEN_HASHES = {
    "S300k.parquet": "4e118639dd4aae11bb1950d8933a1b21ce6ec2ff18129dbaee444b8728cedde2",
    "inner_calibration.parquet": "142fbf5c347199e8a93cb497c9d2745e7229076df20faaf8c5b7f58083b3c484",
    "inner_validation.parquet": "75a5575275c8b2a3f945e66c5e70ae5b57c6464e172b35e810114ae15bcc685d",
}


class TopologyDataset(Dataset):
    def __init__(self, triples: list[tuple[str, str, str]]):
        self.triples = triples

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, index: int):
        parent, context, fragment = self.triples[index]
        return parent, context, fragment, derive_fragment_topology(parent, context, fragment)


def identity_collate(items):
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=[
            Path("data/processed/application/m7/support_sets/S300k.parquet"),
            Path("data/processed/application/m7/support_sets/inner_calibration.parquet"),
            Path("data/processed/application/m7/support_sets/inner_validation.parquet"),
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/application/m8/features/topology_fragment.lmdb"),
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="仅用于 smoke；正式 cache 禁止设置")
    parser.add_argument(
        "--input-manifest",
        type=Path,
        help="新协议正式数据清单；提供后按清单中的路径和 SHA 验证 inputs",
    )
    args = parser.parse_args()

    registered_hashes: dict[Path, str] = {}
    input_manifest_sha256 = None
    if args.input_manifest is not None:
        manifest_path = args.input_manifest.resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for artifact in manifest.get("artifacts", {}).values():
            registered_hashes[Path(artifact["path"]).resolve()] = str(artifact["sha256"])
        if not registered_hashes:
            raise ValueError("input manifest 未登记任何 artifacts")
        input_manifest_sha256 = sha256_file(manifest_path)

    triples: set[tuple[str, str, str]] = set()
    inputs = []
    for path in args.inputs:
        resolved = path.resolve()
        observed_hash = sha256_file(resolved)
        expected_hash = (
            registered_hashes.get(resolved)
            if args.input_manifest is not None
            else FROZEN_HASHES.get(resolved.name)
        )
        if args.limit is None and expected_hash != observed_hash:
            raise RuntimeError(f"冻结数据哈希不一致：{resolved.name} {observed_hash} != {expected_hash}")
        table = pq.read_table(
            resolved,
            columns=[
                "molecule_a_smiles",
                "molecule_b_smiles",
                "context_smiles",
                "fragment_a",
                "fragment_b",
            ],
        )
        columns = {name: table[name].to_pylist() for name in table.column_names}
        for parent_a, parent_b, context, fragment_a, fragment_b in zip(
            columns["molecule_a_smiles"],
            columns["molecule_b_smiles"],
            columns["context_smiles"],
            columns["fragment_a"],
            columns["fragment_b"],
        ):
            triples.add((str(parent_a), str(context), str(fragment_a)))
            triples.add((str(parent_b), str(context), str(fragment_b)))
        inputs.append(
            {"path": str(resolved), "rows": table.num_rows, "sha256": observed_hash}
        )

    ordered = sorted(triples)
    if args.limit is not None:
        ordered = ordered[: args.limit]
    loader = DataLoader(
        TopologyDataset(ordered),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=identity_collate,
        persistent_workers=args.workers > 0,
    )
    output = args.output.resolve()
    started = time.time()
    atom_counts: list[int] = []
    edge_counts: list[int] = []
    fragment_counts: list[int] = []
    with M8TopologyCache(output, readonly=False) as cache:
        for batch_index, batch in enumerate(loader):
            cache.put_many(batch)
            for *_identity, topology in batch:
                atom_counts.append(topology.atom_count)
                edge_counts.append(topology.edge_index.shape[1])
                fragment_counts.append(int(topology.fragment_mask.sum()))
            if batch_index % 100 == 0:
                print(
                    json.dumps(
                        {"batch": batch_index, "entries": cache.count()}, ensure_ascii=False
                    ),
                    flush=True,
                )
        count = cache.count()
    if count != len(ordered):
        raise RuntimeError(f"M8 topology cache 数量不一致：{count} != {len(ordered)}")

    manifest = {
        "schema_version": M8_TOPOLOGY_CACHE_SCHEMA_VERSION,
        "created_utc": utc_now(),
        "status": "smoke" if args.limit is not None else "formal_frozen_data_cache",
        "inputs": inputs,
        "data_mutation": False,
        "key": "SHA256(parent_smiles\\0context_smiles\\0fragment_smiles\\0)",
        "output": str(output),
        "entries": count,
        "unique_triples_before_limit": len(triples),
        "limit": args.limit,
        "rdkit_version": rdkit.__version__,
        "atom_count": {"min": min(atom_counts), "max": max(atom_counts)},
        "directed_edge_count": {"min": min(edge_counts), "max": max(edge_counts)},
        "fragment_atom_count": {"min": min(fragment_counts), "max": max(fragment_counts)},
        "failures": 0,
        "elapsed_seconds": time.time() - started,
        "workers": args.workers,
        "host_cpu_count": os.cpu_count(),
        "input_manifest": str(args.input_manifest.resolve()) if args.input_manifest else None,
        "input_manifest_sha256": input_manifest_sha256,
    }
    manifest_path = output.parent / "topology_fragment.manifest.json"
    atomic_write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                **manifest,
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
