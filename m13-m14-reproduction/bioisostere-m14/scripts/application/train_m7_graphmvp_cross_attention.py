#!/usr/bin/env python3
"""在 M7 确定性支持集上训练 GraphMVP—ESM2 交叉注意力 ΔpActivity 模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.cross_attention_model import M7GraphMVPCrossAttentionDelta
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_feature_cache import GraphMVPTokenCache
from bioisostere_pipeline.modeling.m7_protein_cache import ESMResidueTokenCache
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.metrics import classification_metrics, regression_metrics


FOUR_CLASS_NAMES = ("delta_lt_minus_1", "delta_minus_1_to_0", "delta_0_to_1", "delta_gt_1")
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256, includeChirality=True)
_PROCESS_CACHES: dict[str, GraphMVPTokenCache] = {}
_PROCESS_PROTEIN_CACHES: dict[str, ESMResidueTokenCache] = {}


@lru_cache(maxsize=500_000)
def local_fingerprint(smiles: str) -> Tensor:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"局部 Morgan 无法解析：{smiles!r}")
    fingerprint = _MORGAN.GetFingerprint(molecule)
    array = np.zeros((256,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    return torch.from_numpy(array)


def _cache(path: str) -> GraphMVPTokenCache:
    if path not in _PROCESS_CACHES:
        _PROCESS_CACHES[path] = GraphMVPTokenCache(path, readonly=True)
    return _PROCESS_CACHES[path]


def _protein_cache(path: str) -> ESMResidueTokenCache:
    if path not in _PROCESS_PROTEIN_CACHES:
        _PROCESS_PROTEIN_CACHES[path] = ESMResidueTokenCache(path, readonly=True)
    return _PROCESS_PROTEIN_CACHES[path]


class M7Dataset(Dataset):
    COLUMNS = [
        "evidence_id", "molecule_a_smiles", "molecule_b_smiles", "fragment_a", "fragment_b",
        "context_smiles", "sequence_sha256", "standard_type", "delta_pactivity",
        "activity_four_class", "four_class_conflict", "quality_tier", "sequence_cluster", "target_chembl_id",
        "molecule_a_id", "molecule_b_id", "undirected_replacement",
    ]

    def __init__(self, parquet_path: Path, esm_cache_path: Path, graph_cache_path: Path,
                 *, protein_mode: str = "pooled", protein_residue_cache_path: Path | None = None):
        table = pq.read_table(parquet_path, columns=self.COLUMNS)
        self.columns = {name: table[name].to_pylist() for name in self.COLUMNS}
        if protein_mode not in {"pooled", "residue", "hybrid"}: raise ValueError("protein_mode 只能为 pooled/residue/hybrid")
        self.protein_mode=protein_mode; self.protein_residue_cache_path=None
        if protein_mode in {"pooled","hybrid"}:
            esm = torch.load(esm_cache_path, map_location="cpu", weights_only=False)
            features = esm["features"].float()
            if features.ndim != 2 or features.shape[1] != 961:
                raise ValueError(f"ESM pooled cache 形状错误：{tuple(features.shape)}")
            self.esm_mean = features[:, :480].contiguous(); self.esm_max = features[:, 480:960].contiguous()
            self.esm_index = {str(value): index for index, value in enumerate(esm["sequence_sha256_by_index"])}
            missing = set(map(str, self.columns["sequence_sha256"])) - set(self.esm_index)
            if missing: raise KeyError(f"ESM cache 缺少 {len(missing)} 条序列")
        if protein_mode in {"residue","hybrid"}:
            if protein_residue_cache_path is None: raise ValueError("residue 模式必须提供 protein_residue_cache_path")
            self.protein_residue_cache_path=str(protein_residue_cache_path.resolve())
        self.graph_cache_path = str(graph_cache_path.resolve())

    def __len__(self) -> int:
        return len(self.columns["evidence_id"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        c = self.columns
        sequence_sha=str(c["sequence_sha256"][index])
        item = {
            "index": index,
            "evidence_id": str(c["evidence_id"][index]),
            "sequence_sha256": sequence_sha,
            "source_tokens": _cache(self.graph_cache_path).get(str(c["molecule_a_smiles"][index])),
            "destination_tokens": _cache(self.graph_cache_path).get(str(c["molecule_b_smiles"][index])),
            "source_fragment": str(c["fragment_a"][index]),
            "destination_fragment": str(c["fragment_b"][index]),
            "context": str(c["context_smiles"][index]),
            "endpoint": 0 if str(c["standard_type"][index]).upper() == "KI" else 1,
            "delta": float(c["delta_pactivity"][index]),
            "class_label": FOUR_CLASS_NAMES.index(str(c["activity_four_class"][index])),
            "class_mask": not bool(c["four_class_conflict"][index]),
            "quality_tier": str(c["quality_tier"][index]),
            "sequence_cluster": str(c["sequence_cluster"][index]),
            "target": str(c["target_chembl_id"][index]),
        }
        if self.protein_mode in {"pooled","hybrid"}:
            sequence_index=self.esm_index[sequence_sha]
            item["protein_mean"]=self.esm_mean[sequence_index];item["protein_max"]=self.esm_max[sequence_index]
        if self.protein_mode in {"residue","hybrid"}:
            item["protein_residue_tokens"]=_protein_cache(self.protein_residue_cache_path).get(sequence_sha)
        return item


def _pad_tokens(values: list[Tensor]) -> tuple[Tensor, Tensor]:
    maximum = max(value.shape[0] for value in values)
    result = torch.zeros((len(values), maximum, values[0].shape[1]), dtype=torch.float16)
    mask = torch.zeros((len(values), maximum), dtype=torch.bool)
    for index, value in enumerate(values):
        result[index, : value.shape[0]] = value
        mask[index, : value.shape[0]] = True
    return result, mask


def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    source, source_mask = _pad_tokens([item["source_tokens"] for item in items])
    destination, destination_mask = _pad_tokens([item["destination_tokens"] for item in items])
    contexts = [local_fingerprint(item["context"]) for item in items]
    source_local = torch.stack([
        torch.stack([local_fingerprint(item["source_fragment"]), contexts[index]])
        for index, item in enumerate(items)
    ])
    destination_local = torch.stack([
        torch.stack([local_fingerprint(item["destination_fragment"]), contexts[index]])
        for index, item in enumerate(items)
    ])
    if "protein_residue_tokens" in items[0]:
        protein_tokens,protein_mask=_pad_tokens([item["protein_residue_tokens"] for item in items])
    else:
        protein_tokens=torch.stack([torch.stack([item["protein_mean"], item["protein_max"]]) for item in items])
        protein_mask=torch.ones((len(items),2),dtype=torch.bool)
    result = {
        "indices": [item["index"] for item in items], "evidence_ids": [item["evidence_id"] for item in items],
        "source_tokens": source, "source_mask": source_mask,
        "destination_tokens": destination, "destination_mask": destination_mask,
        "source_knowledge": torch.stack([value.mean(0) for value in [item["source_tokens"] for item in items]]),
        "destination_knowledge": torch.stack([value.mean(0) for value in [item["destination_tokens"] for item in items]]),
        "source_local_tokens": source_local, "destination_local_tokens": destination_local,
        "source_local_mask": torch.ones((len(items), 2), dtype=torch.bool),
        "destination_local_mask": torch.ones((len(items), 2), dtype=torch.bool),
        "protein_tokens": protein_tokens, "protein_mask": protein_mask,
        "endpoint": torch.tensor([item["endpoint"] for item in items]),
        "delta": torch.tensor([item["delta"] for item in items], dtype=torch.float32),
        "class_label": torch.tensor([item["class_label"] for item in items], dtype=torch.long),
        "class_mask": torch.tensor([item["class_mask"] for item in items], dtype=torch.bool),
        "quality_tier": [item["quality_tier"] for item in items],
        "sequence_cluster": [item["sequence_cluster"] for item in items], "target": [item["target"] for item in items],
    }
    if "protein_residue_tokens" in items[0] and "protein_mean" in items[0]:
        result["protein_summary_tokens"]=torch.stack([
            torch.stack([item["protein_mean"],item["protein_max"]]) for item in items
        ])
        result["protein_summary_mask"]=torch.ones((len(items),2),dtype=torch.bool)
    return result


def device_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if isinstance(value, Tensor) else value for key, value in batch.items()}


def model_batch(batch: dict[str, Any]) -> dict[str, Tensor]:
    keys = {
        "source_tokens", "source_mask", "destination_tokens", "destination_mask",
        "source_knowledge", "destination_knowledge", "source_local_tokens", "destination_local_tokens",
        "source_local_mask", "destination_local_mask", "protein_tokens", "protein_mask", "endpoint",
    }
    keys.update({key for key in ("protein_summary_tokens","protein_summary_mask") if key in batch})
    return {key: batch[key] for key in keys}


def swap_model_batch(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    swapped = dict(batch)
    for left, right in [
        ("source_tokens", "destination_tokens"), ("source_mask", "destination_mask"),
        ("source_knowledge", "destination_knowledge"),
        ("source_local_tokens", "destination_local_tokens"),
        ("source_local_mask", "destination_local_mask"),
    ]:
        swapped[left], swapped[right] = batch[right], batch[left]
    return swapped


def compute_metrics(truth: list[float], prediction: list[float], labels: list[int], logits: list[list[float]]) -> dict[str, Any]:
    probability = torch.tensor(logits).softmax(-1).numpy()
    result = {"regression": regression_metrics(truth, prediction)}
    result["classification"] = classification_metrics(
        labels, probability.argmax(1), class_names=FOUR_CLASS_NAMES
    )
    return result


@torch.inference_mode()
def evaluate(model, dataset: M7Dataset, indices: list[int], args, device, rank, world_size) -> tuple[dict[str, Any] | None, float]:
    model.eval()
    local_indices = indices[rank::world_size]
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, sampler=local_indices, num_workers=args.workers,
                        collate_fn=collate, persistent_workers=args.workers > 0, pin_memory=True)
    payload = {"index": [], "truth": [], "prediction": [], "label": [], "logits": [], "class_mask": [],
               "tier": [], "cluster": [], "target": []}
    max_antisymmetry = 0.0
    for batch_index, batch in enumerate(loader):
        batch = device_batch(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(model_batch(batch))
            if batch_index == 0:
                reverse = model(swap_model_batch(model_batch(batch)))
                max_antisymmetry = max(max_antisymmetry, float((output.regression + reverse.regression).abs().max()))
        payload["index"].extend(batch["indices"])
        payload["truth"].extend(batch["delta"].cpu().tolist())
        payload["prediction"].extend(output.regression.float().cpu().tolist())
        payload["label"].extend(batch["class_label"].cpu().tolist())
        payload["logits"].extend(output.logits.float().cpu().tolist())
        payload["class_mask"].extend(batch["class_mask"].cpu().tolist())
        payload["tier"].extend(batch["quality_tier"]); payload["cluster"].extend(batch["sequence_cluster"])
        payload["target"].extend(batch["target"])
    gathered = [None for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(payload, gathered, dst=0)
    anti = torch.tensor(max_antisymmetry, device=device)
    dist.all_reduce(anti, op=dist.ReduceOp.MAX)
    if rank != 0:
        return None, float(anti.item())
    merged = {key: sum((part[key] for part in gathered), []) for key in payload}
    order = np.argsort(merged["index"])
    for key in merged:
        merged[key] = [merged[key][i] for i in order]
    if len(set(merged["index"])) != len(indices) or len(merged["index"]) != len(indices):
        raise RuntimeError("分布式评价 ID 并集/唯一性审计失败")
    main = compute_metrics(merged["truth"], merged["prediction"], merged["label"], merged["logits"])
    class_valid = [i for i, valid in enumerate(merged["class_mask"]) if valid]
    main["classification_nonconflict"] = compute_metrics(
        [merged["truth"][i] for i in class_valid], [merged["prediction"][i] for i in class_valid],
        [merged["label"][i] for i in class_valid], [merged["logits"][i] for i in class_valid],
    )["classification"]
    main["rows"] = len(indices); main["class_nonconflict_rows"] = len(class_valid)
    main["exact_zero_delta_rows"] = int(sum(value == 0.0 for value in merged["truth"]))
    main["four_class_boundaries"] = ["delta<-1", "-1<=delta<0", "0<=delta<=1", "delta>1"]
    main["max_bf16_antisymmetry_error"] = float(anti.item())
    return main, float(anti.item())


def write_epoch_sampler(path: Path, dataset: M7Dataset, order: list[int], epoch: int, seed: int, world_size: int) -> dict[str, Any]:
    ids = [dataset.columns["evidence_id"][index] for index in order]
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    table = pa.table({"global_order": pa.array(range(len(ids)), pa.int64()), "evidence_id": ids,
                      "rank": pa.array([index % world_size for index in range(len(ids))], pa.int8())})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return {"epoch": epoch, "seed": seed, "count": len(ids), "ordered_id_sha256": digest,
            "path": str(path), "sha256": sha256_file(path), "world_size": world_size,
            "rank_intersection_count": 0, "rank_union_matches": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 M7 GraphMVP cross-attention")
    parser.add_argument("--train", type=Path, default=Path("data/processed/application/m7/support_sets/S100k.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"))
    parser.add_argument("--graph-cache", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.lmdb"))
    parser.add_argument("--graph-manifest", type=Path, default=Path("data/processed/application/m7/features/graphmvp_tokens.manifest.json"))
    parser.add_argument("--esm-cache", type=Path, default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"))
    parser.add_argument("--esm-manifest", type=Path, default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.manifest.json"))
    parser.add_argument("--protein-mode", choices=["pooled","residue","hybrid"], default="pooled")
    parser.add_argument("--protein-residue-cache", type=Path, default=Path("data/processed/application/m7/features/esm2_residue_tokens.lmdb"))
    parser.add_argument("--protein-residue-manifest", type=Path, default=Path("data/processed/application/m7/features/esm2_residue_tokens.manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--protein-latents", type=int, choices=[16, 32], default=16)
    parser.add_argument("--cross-layers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--lambda-cls", type=float, default=0.2)
    parser.add_argument("--init-checkpoint", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("M7 正式训练必须使用 CUDA")
    rank = int(os.environ.get("RANK", 0)); world_size = int(os.environ.get("WORLD_SIZE", 1)); local_rank = int(os.environ.get("LOCAL_RANK", 0))
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
    random.seed(args.seed + rank); np.random.seed(args.seed + rank); torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    output_dir = args.output.resolve(); output_dir.mkdir(parents=True, exist_ok=True)
    dataset_kwargs={"protein_mode":args.protein_mode,"protein_residue_cache_path":args.protein_residue_cache}
    train_dataset = M7Dataset(args.train.resolve(), args.esm_cache.resolve(), args.graph_cache.resolve(),**dataset_kwargs)
    validation_dataset = M7Dataset(args.validation.resolve(), args.esm_cache.resolve(), args.graph_cache.resolve(),**dataset_kwargs)
    model = M7GraphMVPCrossAttentionDelta(
        local_edit_dim=256, dimension=384, cross_layers=args.cross_layers, heads=8, class_count=4,
        dropout=args.dropout, protein_latent_count=args.protein_latents, protein_layers=2,
        hybrid_protein=args.protein_mode=="hybrid",
    ).to(device)
    initialization={"mode":"random"}
    if args.init_checkpoint is not None:
        initial=torch.load(args.init_checkpoint.resolve(),map_location="cpu",weights_only=False)
        missing,unexpected=model.load_state_dict(initial["model"],strict=False)
        allowed_missing={name for name in model.state_dict() if name.startswith("residue_protein_encoder.") or name=="residue_gate_logit"}
        if set(missing)!=allowed_missing or unexpected:
            raise RuntimeError(f"warm start 键不符合预期 missing={missing}, unexpected={unexpected}")
        if model.residue_protein_encoder is not None:
            model.residue_protein_encoder.load_state_dict(model.protein_encoder.state_dict(),strict=True)
        initialization={"mode":"warm_start_pooled","checkpoint":str(args.init_checkpoint.resolve()),
                        "sha256":sha256_file(args.init_checkpoint),"missing_initialized":sorted(missing)}
    model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    labels = np.array([FOUR_CLASS_NAMES.index(str(v)) for v in train_dataset.columns["activity_four_class"]])
    valid = ~np.array(train_dataset.columns["four_class_conflict"], dtype=bool)
    counts = np.bincount(labels[valid], minlength=4)
    class_weight = np.minimum(len(labels[valid]) / (4 * counts), 10.0)
    class_weight = torch.tensor(class_weight, dtype=torch.float32, device=device)
    validation_indices = list(range(len(validation_dataset)))
    best_r2 = -math.inf; best_epoch = 0; stale = 0; history = []; sampler_manifests = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_dataset)))
        random.Random(f"m7-epoch|{args.seed}|{epoch}").shuffle(order)
        local_indices = order[rank::world_size]
        sizes = [len(order[r::world_size]) for r in range(world_size)]
        if len(set(math.ceil(size / args.batch_size) for size in sizes)) != 1:
            raise RuntimeError(f"各 rank optimizer step 不平衡：{sizes}")
        if rank == 0:
            sampler_manifests.append(write_epoch_sampler(
                output_dir / "sampler" / f"epoch-{epoch:03d}.parquet", train_dataset, order, epoch, args.seed, world_size
            ))
        loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=local_indices, num_workers=args.workers,
                            collate_fn=collate, persistent_workers=args.workers > 0, pin_memory=True)
        model.train(); loss_sum = torch.zeros(4, device=device); optimizer.zero_grad(set_to_none=True)
        for batch in loader:
            batch = device_batch(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(model_batch(batch))
                regression_loss = F.huber_loss(prediction.regression.float(), batch["delta"], delta=0.5)
                mask = batch["class_mask"]
                classification_loss = F.cross_entropy(prediction.logits[mask].float(), batch["class_label"][mask], weight=class_weight)
                loss = regression_loss + args.lambda_cls * classification_loss
            if not torch.isfinite(loss): raise FloatingPointError("M7 loss 出现 NaN/Inf")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); optimizer.zero_grad(set_to_none=True)
            loss_sum += torch.tensor([float(loss.detach()), float(regression_loss.detach()), float(classification_loss.detach()), 1], device=device)
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        metrics, anti = evaluate(model.module, validation_dataset, validation_indices, args, device, rank, world_size)
        scheduler.step()
        if rank == 0:
            row = {"epoch": epoch, "train_loss": float(loss_sum[0] / loss_sum[3]),
                   "train_regression_loss": float(loss_sum[1] / loss_sum[3]),
                   "train_classification_loss": float(loss_sum[2] / loss_sum[3]),
                   "lr": optimizer.param_groups[0]["lr"], "validation": metrics, "utc": utc_now()}
            history.append(row); current = metrics["regression"]["r2"]
            print(json.dumps({"epoch": epoch, "train_loss": row["train_loss"], "validation_r2": current,
                              "validation_mae": metrics["regression"]["mae"],
                              "validation_rmse": metrics["regression"]["rmse"],
                              "validation_mcc_4class": metrics["classification_nonconflict"]["mcc"],
                              "validation_macro_f1_4class": metrics["classification_nonconflict"]["macro_f1"],
                              "antisymmetry": anti}, ensure_ascii=False), flush=True)
            checkpoint = {"schema_version": "1.0.0", "model": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                          "epoch": epoch, "config": vars(args), "metrics": metrics, "class_counts": counts.tolist(),
                          "class_weights": class_weight.cpu().tolist()}
            torch.save(checkpoint, output_dir / "last.pt")
            if current > best_r2 + 0.001:
                best_r2=current; best_epoch=epoch; stale=0; torch.save(checkpoint, output_dir / "best.pt")
            else: stale += 1
            stop = epoch >= args.min_epochs and stale >= args.patience
        else: stop = False
        flag = torch.tensor(int(stop), device=device); dist.broadcast(flag, src=0); dist.barrier()
        if flag.item(): break
    if rank == 0:
        best = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
        summary = {
            "schema_version": "1.1.0", "status": "completed",
            "model_name": f"M7GraphMVPCrossAttentionDelta-{args.protein_mode}-4Class",
            "created_utc": utc_now(), "elapsed_seconds": time.time()-started, "world_size": world_size,
            "physical_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "inputs": {"train_sha256": sha256_file(args.train), "validation_sha256": sha256_file(args.validation),
                       "graph_manifest_sha256": sha256_file(args.graph_manifest),
                       "protein_manifest_sha256": sha256_file(args.protein_residue_manifest if args.protein_mode in {"residue","hybrid"} else args.esm_manifest)},
            "train_rows": len(train_dataset), "validation_rows": len(validation_dataset),
            "class_counts_nonconflict": counts.tolist(), "class_weights": class_weight.cpu().tolist(),
            "best_epoch": best_epoch, "best_validation": best["metrics"], "history": history,
            "sampler_manifests": sampler_manifests, "best_checkpoint": str(output_dir / "best.pt"),
            "best_checkpoint_sha256": sha256_file(output_dir / "best.pt"),
            "initialization": initialization,
            "test_evaluation": "not_performed_old_test_retired",
            "heads": {
                "classification": {"classes": list(FOUR_CLASS_NAMES), "swap_permutation": [3, 2, 1, 0]},
                "regression": {"target": "canonical_B_minus_A_delta_pActivity", "metrics": ["mae", "r2", "rmse", "spearman", "median_absolute_error"]},
            },
            "protein_token_mode": args.protein_mode,
        }
        atomic_write_json(output_dir / "summary.json", summary)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
