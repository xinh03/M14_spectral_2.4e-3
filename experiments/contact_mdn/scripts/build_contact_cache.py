#!/usr/bin/env python3
"""Build all-atom ligand/pocket tensors from PBCNet2 template complexes.

The contact-MDN branch in M14 needs a *posed* ligand and an all-atom pocket.
M12 train has no experimental poses, so we reuse the PBCNet2 template-aligned
SDF/pocket cache (same protocol as PBCNet2/PIGNet2 Track A/B).

Output: one .pt per target_chembl_id with
  pocket_type [P], pocket_xyz [P,3]
  molecules: {molecule_id: lig_type [L], lig_xyz [L,3],
              bond_index [2,E], bond_type [E]}
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "m13-m14-reproduction/data/processed/application/m12/iid_dev_multiscenario_test"
MAX_POCKET = 256
MAX_LIGAND = 80


def target_to_chembl() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name in ("train_clean.parquet", "validation.parquet", "test_scenarios/sequence_cluster_cold.parquet"):
        path = DATA / name
        if not path.exists():
            continue
        frame = pd.read_parquet(path, columns=["target_id", "target_chembl_id"])
        for target, chembl in frame.drop_duplicates().itertuples(index=False):
            mapping[str(int(target))] = str(chembl)
    return mapping


def cap_indices(xyz: np.ndarray, maximum: int) -> np.ndarray:
    if len(xyz) <= maximum:
        return np.arange(len(xyz))
    centre = xyz.mean(axis=0, keepdims=True)
    order = np.argsort(np.linalg.norm(xyz - centre, axis=1))
    return np.sort(order[:maximum])


def atom_types(mol: Chem.Mol) -> np.ndarray:
    return np.asarray([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=np.int16)


def process_target(task: dict) -> dict:
    target = str(task["target"])
    chembl = task["chembl"]
    work = Path(task["work"])
    out = Path(task["output"]) / f"target_{chembl}.pt"
    if out.exists():
        return {"target": target, "chembl": chembl, "status": "cached"}
    pocket_path = work / "targets" / target / "pocket.pdb"
    pose_dir = work / "poses" / target
    if not pocket_path.exists() or not pose_dir.exists():
        return {"target": target, "chembl": chembl, "status": "missing"}
    pocket = Chem.MolFromPDBFile(str(pocket_path), sanitize=False, removeHs=True, proximityBonding=True)
    if pocket is None:
        return {"target": target, "chembl": chembl, "status": "bad_pocket"}
    pocket_xyz = np.asarray(pocket.GetConformer().GetPositions(), dtype=np.float32)
    keep = cap_indices(pocket_xyz, MAX_POCKET)
    pocket_xyz = pocket_xyz[keep]
    pocket_type = atom_types(pocket)[keep]
    molecules = {}
    for sdf in sorted(pose_dir.glob("*.sdf")):
        ligand = Chem.MolFromMolFile(str(sdf), sanitize=True, removeHs=True)
        if ligand is None or ligand.GetNumAtoms() == 0:
            continue
        xyz = np.asarray(ligand.GetConformer().GetPositions(), dtype=np.float32)
        if len(xyz) > MAX_LIGAND:
            keep_l = cap_indices(xyz, MAX_LIGAND)
            ligand = Chem.RenumberAtoms(ligand, [int(i) for i in keep_l])
            xyz = np.asarray(ligand.GetConformer().GetPositions(), dtype=np.float32)
        bonds = []
        for bond in ligand.GetBonds():
            bonds.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), int(bond.GetBondTypeAsDouble())))
        if bonds:
            bond_index = torch.tensor([[a for a, _, _ in bonds], [b for _, b, _ in bonds]], dtype=torch.long)
            bond_type = torch.tensor([t for _, _, t in bonds], dtype=torch.long)
        else:
            bond_index = torch.empty((2, 0), dtype=torch.long)
            bond_type = torch.empty((0,), dtype=torch.long)
        molecules[sdf.stem] = {
            "lig_type": torch.from_numpy(atom_types(ligand).astype(np.int64)),
            "lig_xyz": torch.from_numpy(xyz),
            "bond_index": bond_index,
            "bond_type": bond_type,
        }
    torch.save(
        {
            "pocket_type": torch.from_numpy(pocket_type.astype(np.int64)),
            "pocket_xyz": torch.from_numpy(pocket_xyz),
            "molecules": molecules,
        },
        out,
    )
    return {"target": target, "chembl": chembl, "status": "ok", "molecules": len(molecules)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mapping = target_to_chembl()
    manifest = pd.read_csv(args.work / "manifest.csv", dtype={"target_id": str})
    manifest = manifest[manifest["ok"] == True]  # noqa: E712
    targets = sorted(manifest["target_id"].astype(str).unique())
    tasks = [
        {"target": target, "chembl": mapping.get(target), "work": str(args.work), "output": str(args.output)}
        for target in targets
        if mapping.get(target)
    ]
    summary = []
    with mp.Pool(args.workers) as pool:
        for index, result in enumerate(pool.imap_unordered(process_target, tasks), 1):
            summary.append(result)
            if index % 50 == 0:
                print(f"[contact-cache] {index}/{len(tasks)} {result}", flush=True)
    pd.DataFrame(summary).to_csv(args.output / "manifest.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[contact-cache] {len(summary)} targets -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
