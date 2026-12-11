"""确定性、全局唯一的 M7 evidence-unit 动态采样。"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable, Sequence


def _score(evidence_id: str, seed: int) -> str:
    return hashlib.sha256(f"m7-support|{seed}|{evidence_id}".encode("utf-8")).hexdigest()


def nested_support_sets(
    evidence_ids: Iterable[str], sizes: Sequence[int] = (100_000, 300_000, 600_000), *, seed: int = 20260801
) -> dict[int, tuple[str, ...]]:
    unique = sorted(set(map(str, evidence_ids)), key=lambda value: (_score(value, seed), value))
    if not unique:
        raise ValueError("evidence_ids 不能为空")
    result: dict[int, tuple[str, ...]] = {}
    for size in sorted(set(int(value) for value in sizes)):
        if size <= 0:
            raise ValueError("support size 必须为正整数")
        result[size] = tuple(unique[: min(size, len(unique))])
    return result


@dataclass(frozen=True)
class EpochEvidenceManifest:
    epoch: int
    seed: int
    evidence_ids: tuple[str, ...]
    sha256: str

    def rank_ids(self, rank: int, world_size: int) -> tuple[str, ...]:
        if not 0 <= rank < world_size:
            raise ValueError("rank 必须位于 [0, world_size)")
        return self.evidence_ids[rank::world_size]


def build_epoch_manifest(evidence_ids: Iterable[str], *, epoch: int, seed: int) -> EpochEvidenceManifest:
    values = list(map(str, evidence_ids))
    if len(values) != len(set(values)):
        raise ValueError("一个 epoch 的 evidence ID 必须全局唯一")
    generator = random.Random(f"m7-epoch|{seed}|{epoch}")
    generator.shuffle(values)
    payload = "\n".join(values).encode("utf-8")
    return EpochEvidenceManifest(epoch=epoch, seed=seed, evidence_ids=tuple(values), sha256=hashlib.sha256(payload).hexdigest())


def audit_rank_partition(manifest: EpochEvidenceManifest, world_size: int) -> dict[str, int | bool]:
    shards = [manifest.rank_ids(rank, world_size) for rank in range(world_size)]
    union = set().union(*map(set, shards))
    intersections = sum(len(set(shards[left]) & set(shards[right])) for left in range(world_size) for right in range(left + 1, world_size))
    return {
        "world_size": world_size,
        "manifest_count": len(manifest.evidence_ids),
        "union_count": len(union),
        "intersection_count": intersections,
        "union_matches": union == set(manifest.evidence_ids),
        "optimizer_steps_balanced_with_drop_last": max(map(len, shards)) - min(map(len, shards)) <= 1,
    }

