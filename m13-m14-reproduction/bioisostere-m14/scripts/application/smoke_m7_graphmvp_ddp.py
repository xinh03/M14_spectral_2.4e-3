#!/usr/bin/env python3
"""在 CUDA 6/7 上运行 GraphMVP+M7 共享塔 100-step DDP 工程 smoke。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch_geometric.data import Batch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from bioisostere_pipeline.modeling.cross_attention_model import M7CrossAttentionDelta
from bioisostere_pipeline.modeling.graphmvp_adapter import GraphMVPEncoder, smiles_to_graphmvp


SMILES = (
    "CCO", "CCN", "CC(=O)O", "CC(=O)N", "c1ccccc1", "c1ccncc1", "N#CC1=CC=CC=C1", "O=C(O)c1ccccc1",
)


class SmokeM7(nn.Module):
    def __init__(self, checkpoint: Path):
        super().__init__()
        self.molecule = GraphMVPEncoder(checkpoint, freeze=False)
        self.delta = M7CrossAttentionDelta(
            molecule_dim=300, protein_dim=48, knowledge_dim=300, dimension=64,
            endpoint_dim=8, cross_layers=1, heads=4, dropout=0.0,
        )

    def forward(self, source: Batch, destination: Batch, protein: torch.Tensor, protein_mask: torch.Tensor):
        source_encoded = self.molecule(source)
        destination_encoded = self.molecule(destination)
        batch = {
            "source_tokens": source_encoded.tokens,
            "source_mask": source_encoded.token_mask,
            "source_knowledge": source_encoded.graph_embedding,
            "destination_tokens": destination_encoded.tokens,
            "destination_mask": destination_encoded.token_mask,
            "destination_knowledge": destination_encoded.graph_embedding,
            "protein_tokens": protein,
            "protein_mask": protein_mask,
            "endpoint": torch.tensor([0, 1, 0, 1], device=protein.device),
        }
        return self.delta(batch)


def _parameter_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _maximum_parameter_rank_difference(model: nn.Module) -> float:
    maximum = torch.zeros((), device=next(model.parameters()).device)
    for parameter in model.parameters():
        if not torch.isfinite(parameter).all():
            raise RuntimeError("DDP smoke 参数含非有限值")
        reference = parameter.detach().clone()
        dist.broadcast(reference, src=0)
        maximum = torch.maximum(maximum, torch.max(torch.abs(parameter.detach() - reference)))
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return float(maximum.cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, default=Path("third_party/checkpoints/graphmvp/pretraining_model.pth"))
    parser.add_argument("--output", type=Path, default=Path("results/application/modeling/m7_graphmvp_ddp_smoke"))
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, local_rank, world_size = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
    if world_size != 2:
        raise RuntimeError("M7 DDP smoke 要求 world_size=2")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(20260801)
    torch.cuda.manual_seed_all(20260801)

    model = DistributedDataParallel(SmokeM7(args.checkpoint).to(device), device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    source = Batch.from_data_list([smiles_to_graphmvp(value) for value in SMILES[:4]]).to(device)
    destination = Batch.from_data_list([smiles_to_graphmvp(value) for value in SMILES[4:]]).to(device)
    generator = torch.Generator(device=device).manual_seed(9000 + rank)
    protein = torch.randn((4, 32, 48), generator=generator, device=device)
    protein_mask = torch.ones((4, 32), dtype=torch.bool, device=device)
    target = torch.tensor([-0.8, 0.0, 0.9, 1.4], device=device)
    classes = torch.tensor([0, 1, 1, 2], device=device)

    losses = []
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(source, destination, protein, protein_mask)
        loss = F.huber_loss(output.regression, target, delta=0.5) + 0.2 * F.cross_entropy(output.logits, classes)
        if not torch.isfinite(loss):
            raise RuntimeError("DDP smoke 出现非有限 loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    parameter_sha = _parameter_sha256(model.module)
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, parameter_sha)
    maximum_rank_difference = _maximum_parameter_rank_difference(model.module)
    if maximum_rank_difference >= 1e-6:
        raise RuntimeError(
            f"DDP 参数不同步：max_abs={maximum_rank_difference}，local_sha={gathered}"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "1.0.0",
        "status": "passed",
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": torch.cuda.get_device_name(local_rank),
        "device_capability": list(torch.cuda.get_device_capability(local_rank)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": ".".join(map(str, torch.cuda.nccl.version())),
        "steps": args.steps,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "parameter_sha256": parameter_sha,
        "all_rank_parameter_sha256": gathered,
        "maximum_parameter_rank_difference": maximum_rank_difference,
        "checkpoint_coverage": model.module.molecule.checkpoint_coverage,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(local_rank),
    }
    (args.output / f"rank-{rank}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    dist.barrier()
    if rank == 0:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
