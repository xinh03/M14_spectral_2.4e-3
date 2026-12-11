#!/usr/bin/env python3
"""Microbenchmark semantic-equivalent M13-fast fragment packing kernels."""

from __future__ import annotations

import argparse
import json
import time

import torch
from torch import Tensor

from bioisostere_pipeline.modeling.bidirectional_fragment_model import (
    pack_fragment_atoms,
)


def reference_pack(atoms: Tensor, fragment_mask: Tensor) -> tuple[Tensor, Tensor]:
    counts = fragment_mask.sum(dim=1)
    maximum = int(counts.max().item())
    packed = atoms.new_zeros((atoms.shape[0], maximum, atoms.shape[2]))
    valid = torch.zeros(
        (atoms.shape[0], maximum), dtype=torch.bool, device=atoms.device
    )
    for batch_index in range(atoms.shape[0]):
        selected = atoms[batch_index, fragment_mask[batch_index]]
        packed[batch_index, : selected.shape[0]] = selected
        valid[batch_index, : selected.shape[0]] = True
    return packed, valid


def elapsed_ms(function, atoms: Tensor, mask: Tensor, repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        function(atoms, mask)
    if atoms.is_cuda:
        torch.cuda.synchronize(atoms.device)
    started = time.perf_counter()
    for _ in range(repeats):
        function(atoms, mask)
    if atoms.is_cuda:
        torch.cuda.synchronize(atoms.device)
    return (time.perf_counter() - started) * 1_000.0 / repeats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--atom-count", type=int, default=64)
    parser.add_argument("--dimension", type=int, default=384)
    parser.add_argument("--max-fragment-atoms", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    if not 1 <= args.max_fragment_atoms <= args.atom_count:
        raise ValueError("max-fragment-atoms must be within the atom count")
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(20260817)
    atoms = torch.randn(
        args.batch_size,
        args.atom_count,
        args.dimension,
        device=device,
        generator=generator,
    )
    counts = torch.arange(args.batch_size, device=device) % args.max_fragment_atoms + 1
    positions = torch.arange(args.atom_count, device=device).unsqueeze(0)
    mask = positions < counts.unsqueeze(1)

    expected, expected_valid = reference_pack(atoms, mask)
    observed, observed_valid = pack_fragment_atoms(atoms, mask)
    if not torch.equal(expected, observed) or not torch.equal(expected_valid, observed_valid):
        raise RuntimeError("vectorized fragment packing changed the result")

    reference_ms = elapsed_ms(reference_pack, atoms, mask, args.repeats, args.warmup)
    vectorized_ms = elapsed_ms(pack_fragment_atoms, atoms, mask, args.repeats, args.warmup)
    payload = {
        "device": str(device),
        "batch_size": args.batch_size,
        "atom_count": args.atom_count,
        "dimension": args.dimension,
        "max_fragment_atoms": args.max_fragment_atoms,
        "repeats": args.repeats,
        "reference_ms": reference_ms,
        "vectorized_ms": vectorized_ms,
        "speedup": reference_ms / vectorized_ms,
    }
    if atoms.is_cuda:
        payload["gpu_name"] = torch.cuda.get_device_name(device)
        payload["peak_memory_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
