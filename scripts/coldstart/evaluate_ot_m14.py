#!/usr/bin/env python3
"""Evaluate an M14-B5-family checkpoint (including OT variants) on a fixed split.

The evaluator is deliberately split-agnostic: during development point it at
``validation.parquet``; the single preregistered final read points it at
``test_scenarios/sequence_cluster_cold.parquet`` and appends to the access log.

Metrics reuse ``bioisostere_pipeline.coldstart.evaluation.metrics`` so the OT
arms are directly comparable with the V5 line (overall/target/cluster R²,
NDCG@3, anchor NDCG@3/5/10, within-series, Spearman, calibration).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[2]
M14_SRC = REPO_ROOT / "m13-m14-reproduction/bioisostere-m14"
# The M14 tree ships its own ``bioisostere_pipeline`` package; putting the
# repository root first would shadow it.  Keep M14's source on the path and
# load the cold-start metric module by file path below.
for path in (M14_SRC / "src", M14_SRC / "scripts/application"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bioisostere_pipeline.modeling.bidirectional_fragment_model import (  # noqa: E402
    M13ProbabilisticEndpointDelta,
)
from bioisostere_pipeline.modeling.m8_data import collate_m8, model_batch_m8  # noqa: E402
from train_m8_bidirectional_fragment import (  # noqa: E402
    ContactMDNDataset,
    ContextANPDataset,
    HopMorganDataset,
    LigUnityDataset,
    M12Dataset,
)


def _load_root_metrics():
    """Load ``coldstart.evaluation.metrics`` without importing root ``src``.

    ``metrics.py`` imports its sibling ``anchor_ndcg`` by absolute package
    name.  That sibling is dependency-free, so we load it first and register
    the intermediate package names in ``sys.modules``; the metric module then
    resolves normally under its own private name.
    """
    evaluation = REPO_ROOT / "src/bioisostere_pipeline/coldstart/evaluation"
    for name in (
        "bioisostere_pipeline.coldstart",
        "bioisostere_pipeline.coldstart.evaluation",
    ):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = package

    anchor_name = "bioisostere_pipeline.coldstart.evaluation.anchor_ndcg"
    if anchor_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            anchor_name, evaluation / "anchor_ndcg.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[anchor_name] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]

    spec = importlib.util.spec_from_file_location(
        "_ot_root_metrics", evaluation / "metrics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


_ROOT_METRICS = _load_root_metrics()
evaluate_predictions = _ROOT_METRICS.evaluate_predictions

ESM_CACHE = (
    REPO_ROOT
    / "m13-m14-reproduction/data/processed/application/modeling/features/"
    "sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"
)
GRAPH_CACHE = (
    REPO_ROOT
    / "m13-m14-reproduction/data/processed/application/m11/features/graphmvp_tokens.lmdb"
)
TOPOLOGY_CACHE = (
    REPO_ROOT
    / "m13-m14-reproduction/data/processed/application/m11/features/topology_fragment.lmdb"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model(config: dict):
    protein_input_dim = int(
        config.get(
            "protein_input_dim",
            200 if str(config.get("protein_mode", "pooled")) == "psichic_regions" else 480,
        )
    )
    return M13ProbabilisticEndpointDelta(
        atom_input_dim=300,
        protein_input_dim=protein_input_dim,
        dimension=384,
        heads=8,
        interaction_layers=int(config.get("interaction_layers", 3)),
        protein_latent_count=int(config.get("protein_latents", 16)),
        protein_layers=2,
        fragment_cross_layers=int(config.get("fragment_cross_layers", 1)),
        shell_hops=int(config.get("shell_hops", 2)),
        endpoint_count=2,
        endpoint_dim=16,
        dropout=float(config.get("dropout", 0.1)),
        sigma_floor=float(config.get("sigma_floor", 0.05)),
        initial_sigma=float(config.get("initial_sigma", 0.4)),
        scale_mode=str(config.get("scale_mode", "heteroscedastic")),
        detach_scale_features=bool(config.get("detach_scale_features", False)),
        kd_residual_adapter_dim=int(config.get("kd_residual_adapter_dim", 0)),
        use_pocket_phys=bool(config.get("use_pocket_phys", False)),
        pocket_phys_dim=12,
        pocket_phys_bottleneck=int(config.get("pocket_phys_bottleneck", 8)),
        pocket_phys_dropout=float(config.get("pocket_phys_dropout", 0.5)),
        pocket_phys_scale_init=float(config.get("pocket_phys_scale", 1.0)),
        protein_gate_mode=str(config.get("protein_gate_mode", "none")),
        protein_gate_init=float(config.get("protein_gate_init", 0.05)),
        protein_null_prob=float(config.get("protein_null_prob", 0.0)),
        interaction_module=str(config.get("interaction_module", "attention")),
        ot_epsilon=float(config.get("ot_epsilon", 0.1)),
        ot_iterations=int(config.get("ot_iterations", 20)),
        ot_unbalanced=bool(config.get("ot_unbalanced", False)),
        ot_rho=float(config.get("ot_rho", 1.0)),
        ot_temperature=float(config.get("ot_temperature", 1.0)),
        ot_hybrid_init=float(config.get("ot_hybrid_init", 0.0)),
        ot_checkpoint=bool(config.get("ot_checkpoint", False)),
        use_hop_morgan=bool(config.get("use_hop_morgan", False)),
        hop_morgan_hidden=int(config.get("hop_morgan_hidden", 64)),
        use_ligunity=bool(config.get("use_ligunity", False)),
        ligunity_hidden=int(config.get("ligunity_hidden", 64)),
        ligunity_input_dim=int(config.get("ligunity_input_dim", 128)),
        use_contact_mdn=bool(config.get("use_contact_mdn", False)),
        contact_mdn_hidden=int(config.get("contact_mdn_hidden", 128)),
        contact_topk=int(config.get("contact_topk", 8)),
        use_context_anp=bool(config.get("use_context_anp", False)),
        context_anp_hidden=int(config.get("context_anp_hidden", 128)),
        context_topk=int(config.get("context_topk", 16)),
        use_psichic_side_adapter=bool(config.get("use_psichic_side_adapter", False)),
        psichic_pair_dim=int(config.get("psichic_pair_dim", 200)),
    )


def endpoint_from_standard_type(value: object) -> int:
    return 1 if str(value).strip().lower() == "kd" else 0


def build_meta(parquet: Path, frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "evidence_id",
        "target_id",
        "standard_type",
        "sequence_cluster",
        "molecule_a_id",
        "molecule_b_id",
        "delta_pactivity",
    ]
    truth = pd.read_parquet(parquet, columns=columns)
    truth["evidence_id"] = truth["evidence_id"].astype(str)
    frame = frame.copy()
    frame["evidence_id"] = frame["evidence_id"].astype(str)
    merged = frame.merge(truth, on="evidence_id", how="left")
    merged["target_id"] = merged["target_id"].astype(str)
    merged["cluster"] = merged["sequence_cluster"].astype(str)
    merged["molecule_a_id"] = merged["molecule_a_id"].astype(str)
    merged["molecule_b_id"] = merged["molecule_b_id"].astype(str)
    merged["endpoint"] = merged["standard_type"].map(endpoint_from_standard_type).astype(int)
    merged["y"] = merged["delta_pactivity"].astype(float)
    keys = list(
        zip(
            merged["target_id"],
            merged["standard_type"].astype(str),
            merged["molecule_a_id"],
        )
    )
    merged["group_id"] = pd.factorize(pd.Series(keys, dtype="object"), sort=False)[0]
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--access-log", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--hop-morgan-dir",
        type=Path,
        help="V5 hop+morgan feature split directory when the checkpoint uses the side branch",
    )
    parser.add_argument(
        "--ligunity-dir",
        type=Path,
        help="LigUnity ESM2+UniMol embedding split directory when the checkpoint uses that branch",
    )
    parser.add_argument(
        "--contact-cache",
        type=Path,
        help="All-atom contact sidecar directory when the checkpoint uses contact-MDN",
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        help="MetaPLI-style retrieval context bank when the checkpoint uses context-ANP",
    )
    parser.add_argument(
        "--protein-mode",
        default="pooled",
        choices=["pooled", "psichic_regions"],
        help="Protein input mode; psichic_regions matches the B1 PSICHIC checkpoints",
    )
    parser.add_argument(
        "--psichic-region-cache",
        type=Path,
        help="PSICHIC region-token cache directory (required for psichic_regions)",
    )
    parser.add_argument(
        "--psichic-pair-cache",
        type=Path,
        help="Optional PSICHIC pair cache when the checkpoint has the pair adapter",
    )
    args = parser.parse_args()

    if args.output.exists() and (args.output / "metrics.json").exists():
        print(json.dumps({"skipped": str(args.output), "reason": "metrics.json exists"}))
        return

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in args.checkpoint]
    configs = [payload.get("config", {}) for payload in payloads]
    modules = [str(config.get("interaction_module", "attention")) for config in configs]
    print(
        json.dumps(
            {
                "checkpoints": [str(path) for path in args.checkpoint],
                "interaction_module": modules,
                "epochs": [payload.get("epoch") for payload in payloads],
                "device": str(device),
            }
        ),
        flush=True,
    )

    if args.protein_mode == "psichic_regions" and args.psichic_region_cache is None:
        raise ValueError("--protein-mode psichic_regions requires --psichic-region-cache")
    dataset = M12Dataset(
        args.parquet,
        ESM_CACHE,
        GRAPH_CACHE,
        TOPOLOGY_CACHE,
        protein_mode=args.protein_mode,
        psichic_region_cache_path=args.psichic_region_cache,
        psichic_pair_cache_path=args.psichic_pair_cache,
    )
    if any(bool(config.get("use_ligunity", False)) for config in configs):
        if args.ligunity_dir is None:
            raise ValueError("checkpoint uses LigUnity; pass --ligunity-dir")
        dataset = LigUnityDataset(dataset, args.ligunity_dir.resolve())
    if any(bool(config.get("use_hop_morgan", False)) for config in configs):
        if args.hop_morgan_dir is None:
            raise ValueError("checkpoint uses hop+morgan; pass --hop-morgan-dir")
        dataset = HopMorganDataset(dataset, args.hop_morgan_dir.resolve())
    if any(bool(config.get("use_contact_mdn", False)) for config in configs):
        if args.contact_cache is None:
            raise ValueError("checkpoint uses contact-MDN; pass --contact-cache")
        dataset = ContactMDNDataset(dataset, args.contact_cache.resolve())
    if any(bool(config.get("use_context_anp", False)) for config in configs):
        if args.context_cache is None:
            raise ValueError("checkpoint uses context-ANP; pass --context-cache")
        dataset = ContextANPDataset(dataset, args.context_cache.resolve())
    indices = np.arange(len(dataset))
    if 0 < args.limit < len(indices):
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(indices, size=args.limit, replace=False))

    models = []
    for payload, config in zip(payloads, configs):
        model = build_model(config).to(device).eval()
        missing, unexpected = model.load_state_dict(payload["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:5]}")
        if missing:
            raise RuntimeError(f"missing checkpoint keys: {missing[:5]}")
        models.append(model)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=SubsetRandomSampler(indices.tolist()),
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_m8,
    )

    evidence_ids: list[str] = []
    predictions: list[np.ndarray] = []
    sigmas: list[np.ndarray] = []
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            moved = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            if device.type == "cuda":
                model_inputs = model_batch_m8(moved)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = [model(model_inputs) for model in models]
            else:
                moved = {
                    key: value.float() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
                    for key, value in moved.items()
                }
                model_inputs = model_batch_m8(moved)
                outputs = [model(model_inputs) for model in models]
            predictions.append(
                np.mean(
                    [output.regression.float().cpu().numpy() for output in outputs],
                    axis=0,
                )
            )
            log_variance = [
                output.log_variance.float().cpu().numpy()
                for output in outputs
                if output.log_variance is not None
            ]
            if log_variance:
                sigmas.append(np.mean(np.exp(0.5 * np.stack(log_variance, axis=0)), axis=0))
            evidence_ids.extend(str(value) for value in batch["evidence_ids"])
            if step and step % 200 == 0:
                print(json.dumps({"step": step, "rows": len(evidence_ids)}), flush=True)

    mu = np.concatenate(predictions).astype(np.float64)
    frame = pd.DataFrame({"evidence_id": evidence_ids, "mu": mu})
    if sigmas:
        frame["sigma"] = np.concatenate(sigmas).astype(np.float64)
    meta = build_meta(args.parquet, frame)
    if meta["y"].isna().any():
        raise RuntimeError("labels missing after merge; check evidence_id alignment")

    sigma = meta["sigma"].to_numpy(dtype=np.float64) if "sigma" in meta else None
    metrics = evaluate_predictions(
        meta,
        meta["mu"].to_numpy(dtype=np.float64),
        sigma=sigma,
        min_size=20,
        anchor_min_size=10,
    )
    metrics.update(
        {
            "split": str(args.parquet),
            "checkpoints": [str(path) for path in args.checkpoint],
            "interaction_module": modules,
            "protein_mode": args.protein_mode,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta.to_parquet(args.output / "predictions.parquet", index=False)

    if args.access_log is not None:
        args.access_log.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "labels_loaded": "parquet",
            "path": str(args.parquet.resolve()),
            "sha256": sha256_file(args.parquet),
            "utc": datetime.now(timezone.utc).isoformat(),
            "rows": int(len(meta)),
        }
        with args.access_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
