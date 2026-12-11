#!/usr/bin/env python3
"""Build MetaPLI-style cross-target retrieval contexts for M14.

Cold M12 has no same-target labels, so we adapt MetaPLI's context idea to
zero-shot cross-target retrieval: for each query target, retrieve support pairs
from sequence/cluster-disjoint train targets with similar LigUnity protein
embeddings.  The context labels come from train only; cold labels are never
read.

Each context token is [prot128, ligand_a128, ligand_b128, delta, endpoint_ki,
endpoint_kd] and is attached to every row of the query target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "m13-m14-reproduction/data/processed/application/m12/iid_dev_multiscenario_test"
FEAT = REPO / "experiments/ligunity/features/m12"
TRAIN_PAIRS = DATA / "train_clean.parquet"
SPLITS = {
    "train": TRAIN_PAIRS,
    "validation": DATA / "validation.parquet",
    "cold": DATA / "test_scenarios/sequence_cluster_cold.parquet",
}
K = 16


def target_table(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame[["target_id", "target_chembl_id", "sequence_cluster"]]
        .drop_duplicates("target_chembl_id")
        .reset_index(drop=True)
    )


def build() -> None:
    train = pd.read_parquet(TRAIN_PAIRS, columns=["target_id", "target_chembl_id", "sequence_cluster", "standard_type", "delta_pactivity"])
    train_feat = FEAT / "train"
    prot = np.load(train_feat / "ligunity_prot.npy")
    la = np.load(train_feat / "ligunity_a.npy")
    lb = np.load(train_feat / "ligunity_b.npy")
    train_targets = target_table(train)
    # Sample up to 8 support rows per donor target, keeping endpoint diversity.
    donor_rows: dict[str, list[int]] = {}
    train = train.reset_index(drop=True)
    for target, group in train.groupby("target_chembl_id", sort=False):
        idx = group.index.to_numpy()
        kd = idx[(train.loc[idx, "standard_type"].astype(str).str.upper() == "KD").to_numpy()]
        ki = idx[(train.loc[idx, "standard_type"].astype(str).str.upper() == "KI").to_numpy()]
        chosen = list(ki[:6]) + list(kd[:2])
        donor_rows[str(target)] = chosen[:8]
    target_embed = {
        str(row.target_chembl_id): prot[donor_rows[str(row.target_chembl_id)]].mean(axis=0)
        for row in train_targets.itertuples(index=False)
        if donor_rows.get(str(row.target_chembl_id))
    }
    donor_names = sorted(target_embed)
    donor_cluster = dict(zip(train_targets.target_chembl_id.astype(str), train_targets.sequence_cluster.astype(str)))
    donor_matrix = np.stack([target_embed[name] for name in donor_names])
    donor_matrix = donor_matrix / (np.linalg.norm(donor_matrix, axis=1, keepdims=True) + 1e-9)

    for split, path in SPLITS.items():
        frame = pd.read_parquet(path, columns=["target_id", "target_chembl_id", "sequence_cluster", "standard_type", "delta_pactivity"])
        table = target_table(frame)
        split_feat = FEAT / ("test" if split == "cold" else split)
        qprot = np.load(split_feat / "ligunity_prot.npy")
        rows: dict[str, list[int]] = {}
        for target, group in frame.groupby("target_chembl_id", sort=False):
            rows[str(target)] = group.index.to_numpy()[:1]
        out_dir = REPO / "experiments/contact_mdn/context_bank" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for row in table.itertuples(index=False):
            chembl = str(row.target_chembl_id)
            idx = rows.get(chembl)
            if not idx:
                continue
            q = qprot[int(idx[0])]
            q = q / (np.linalg.norm(q) + 1e-9)
            scores = donor_matrix @ q
            query_cluster = str(row.sequence_cluster)
            valid = [
                (score, name)
                for score, name in zip(scores, donor_names)
                if name != chembl and donor_cluster.get(name) != query_cluster
            ][:K]
            tokens = []
            names = []
            for _score, donor in valid[:K]:
                donor_idx = donor_rows.get(donor, [])
                if not donor_idx:
                    continue
                i = donor_idx[0]
                endpoint = 1.0 if str(train.loc[i, "standard_type"]).upper() == "KD" else 0.0
                tokens.append(
                    np.concatenate(
                        [
                            prot[i],
                            la[i],
                            lb[i],
                            np.asarray([float(train.loc[i, "delta_pactivity"])], dtype=np.float32),
                            np.asarray([1.0 - endpoint, endpoint], dtype=np.float32),
                        ]
                    ).astype(np.float32)
                )
                names.append(donor)
            if tokens:
                tensor = torch.from_numpy(np.stack(tokens))
                mask = torch.ones(len(tokens), dtype=torch.bool)
            else:
                tensor = torch.zeros(0, 128 * 3 + 3)
                mask = torch.zeros(0, dtype=torch.bool)
            torch.save({"context": tensor, "mask": mask, "donors": names}, out_dir / f"target_{chembl}.pt")
            manifest[chembl] = {"n": len(tokens), "cluster": query_cluster}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[context] {split}: {len(manifest)} targets -> {out_dir}", flush=True)


if __name__ == "__main__":
    build()
