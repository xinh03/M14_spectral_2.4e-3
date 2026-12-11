#!/usr/bin/env python3
"""逐项审计 M9/M10 真正输入模型的蛋白、分子和拓扑张量。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_feature_cache import GraphMVPTokenCache
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.m8_data import M8_MODEL_BATCH_KEYS


def stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(array.min()),
        "p001": float(np.quantile(array, 0.001)),
        "p01": float(np.quantile(array, 0.01)),
        "median": float(np.median(array)),
        "p99": float(np.quantile(array, 0.99)),
        "p999": float(np.quantile(array, 0.999)),
        "maximum": float(array.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/application/m9/iid_development/iid_train.parquet"))
    parser.add_argument("--graph-cache", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.lmdb"))
    parser.add_argument("--graph-manifest", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.manifest.json"))
    parser.add_argument("--esm-cache", type=Path, default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"))
    parser.add_argument("--topology-manifest", type=Path, default=Path("data/processed/application/m8/features/topology_fragment.manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("results/application/modeling/m10_data_cleaning/model_input_tensor_audit.json"))
    args = parser.parse_args()

    table = pq.read_table(args.train, columns=["molecule_a_smiles", "molecule_b_smiles", "sequence_sha256"])
    smiles = sorted(set(table["molecule_a_smiles"].to_pylist()) | set(table["molecule_b_smiles"].to_pylist()))
    atom_counts: list[float] = []
    token_norms: list[float] = []
    graph_nonfinite = 0
    atom_count_mismatch = 0
    wrong_dimension = 0
    with GraphMVPTokenCache(args.graph_cache, readonly=True) as cache:
        for value in smiles:
            tokens = cache.get(str(value)).float()
            molecule = Chem.MolFromSmiles(str(value))
            if tokens.ndim != 2 or tokens.shape[1] != 300:
                wrong_dimension += 1
                continue
            if not torch.isfinite(tokens).all():
                graph_nonfinite += 1
            if molecule is None or tokens.shape[0] != molecule.GetNumHeavyAtoms():
                atom_count_mismatch += 1
            atom_counts.append(float(tokens.shape[0]))
            token_norms.append(float(tokens.norm(dim=1).mean()))

    esm = torch.load(args.esm_cache, map_location="cpu", weights_only=False)
    used_sequences = set(map(str, table["sequence_sha256"].to_pylist()))
    index = {str(value): idx for idx, value in enumerate(esm["sequence_sha256_by_index"])}
    missing_sequences = sorted(used_sequences - set(index))
    used_features = esm["features"][[index[value] for value in sorted(used_sequences & set(index))]].float()
    topology = json.loads(args.topology_manifest.resolve().read_text())
    graph_manifest = json.loads(args.graph_manifest.resolve().read_text())
    result = {
        "schema_version": "1.0.0",
        "created_utc": utc_now(),
        "train": {"path": str(args.train.resolve()), "sha256": sha256_file(args.train), "rows": table.num_rows},
        "model_batch_keys": sorted(M8_MODEL_BATCH_KEYS),
        "explicitly_not_model_inputs": [
            "target_chembl_id", "target_name", "target_organism", "assay_ids",
            "quality_tier", "confidence", "MAD", "assay_count", "evidence_id",
        ],
        "graphmvp": {
            "unique_smiles_audited": len(smiles),
            "cache_manifest_sha256": sha256_file(args.graph_manifest),
            "pretrained_checkpoint_sha256": graph_manifest["checkpoint_sha256"],
            "checkpoint_coverage": graph_manifest["checkpoint_coverage"],
            "nonfinite_molecules": graph_nonfinite,
            "wrong_token_dimension": wrong_dimension,
            "token_atom_count_mismatch": atom_count_mismatch,
            "atom_count": stats(atom_counts),
            "mean_atom_token_l2": stats(token_norms),
        },
        "esm": {
            "used_unique_sequences": len(used_sequences),
            "missing_sequences": missing_sequences,
            "feature_shape": list(used_features.shape),
            "nonfinite_elements": int((~torch.isfinite(used_features)).sum()),
            "zero_variance_dimensions": int((used_features.var(dim=0) == 0).sum()),
            "row_l2": stats(used_features.norm(dim=1).tolist()),
        },
        "topology": {
            "manifest_sha256": sha256_file(args.topology_manifest),
            "failures": topology["failures"],
            "entries": topology["entries"],
            "atom_count": topology["atom_count"],
            "fragment_atom_count": topology["fragment_atom_count"],
            "directed_edge_count": topology["directed_edge_count"],
        },
        "verdict": "PASS" if not (graph_nonfinite or wrong_dimension or atom_count_mismatch or missing_sequences or int((~torch.isfinite(used_features)).sum()) or topology["failures"]) else "FAIL",
    }
    atomic_write_json(args.output.resolve(), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
