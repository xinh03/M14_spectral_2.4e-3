"""KPGT LiGhT 内部 token 的显式、可测试批处理合同。

该模块不把官方 2304 维 ``generate_fps`` 输出伪装成 token。真正的上游
LiGhT 调用由兼容性门禁完成后注入；这里先冻结 ragged token 拆分语义。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


TOKEN_PAD = 0
TOKEN_TRIPLET = 1
TOKEN_FP_VIRTUAL = 2
TOKEN_MD_VIRTUAL = 3


@dataclass(frozen=True)
class KPGTTokenBatch:
    tokens: Tensor
    token_mask: Tensor
    token_type: Tensor
    graph_index: Tensor
    valid_token_counts: Tensor

    def validate(self) -> None:
        if self.tokens.ndim != 3:
            raise ValueError("tokens 必须是 [B,T,D]")
        batch, length, _ = self.tokens.shape
        if self.token_mask.shape != (batch, length):
            raise ValueError("token_mask 形状不匹配")
        if self.token_type.shape != (batch, length):
            raise ValueError("token_type 形状不匹配")
        if self.graph_index.shape != (batch, length):
            raise ValueError("graph_index 形状不匹配")
        if self.valid_token_counts.shape != (batch,):
            raise ValueError("valid_token_counts 形状不匹配")
        if not torch.equal(self.token_mask.sum(dim=1), self.valid_token_counts):
            raise ValueError("mask 与有效 token 数不一致")
        if torch.any(self.token_type.masked_select(~self.token_mask) != TOKEN_PAD):
            raise ValueError("padding token type 必须为 TOKEN_PAD")


def pack_kpgt_tokens(
    flat_tokens: Tensor,
    graph_token_counts: Sequence[int] | Tensor,
    *,
    knowledge_nodes_per_graph: int = 2,
) -> KPGTTokenBatch:
    """按 DGL ``batch_num_nodes`` 将 flat ``triplet_h`` 拆成逐图 token。

    冻结合同假定 KPGT featurizer 把两个 knowledge virtual node 放在每个图的
    最后两位，依次为 ECFP 和 descriptor；兼容性测试必须用上游 fixture 证明。
    """
    if flat_tokens.ndim != 2:
        raise ValueError("flat_tokens 必须是 [sum(T),D]，不能传 pooled fingerprint")
    counts = [int(value) for value in graph_token_counts]
    if not counts or any(value <= knowledge_nodes_per_graph for value in counts):
        raise ValueError("每个图必须包含普通 triplet token 和两个 knowledge node")
    if sum(counts) != flat_tokens.shape[0]:
        raise ValueError("graph_token_counts 总和与 flat token 数不一致")
    batch, maximum, dimension = len(counts), max(counts), flat_tokens.shape[1]
    tokens = flat_tokens.new_zeros((batch, maximum, dimension))
    mask = torch.zeros((batch, maximum), dtype=torch.bool, device=flat_tokens.device)
    token_type = torch.zeros((batch, maximum), dtype=torch.long, device=flat_tokens.device)
    graph_index = torch.full((batch, maximum), -1, dtype=torch.long, device=flat_tokens.device)
    offset = 0
    for graph, count in enumerate(counts):
        tokens[graph, :count] = flat_tokens[offset : offset + count]
        mask[graph, :count] = True
        token_type[graph, : count - knowledge_nodes_per_graph] = TOKEN_TRIPLET
        token_type[graph, count - 2] = TOKEN_FP_VIRTUAL
        token_type[graph, count - 1] = TOKEN_MD_VIRTUAL
        graph_index[graph, :count] = graph
        offset += count
    result = KPGTTokenBatch(
        tokens=tokens,
        token_mask=mask,
        token_type=token_type,
        graph_index=graph_index,
        valid_token_counts=torch.tensor(counts, dtype=torch.long, device=flat_tokens.device),
    )
    result.validate()
    return result


def triplet_attention_view(batch: KPGTTokenBatch) -> tuple[Tensor, Tensor, Tensor]:
    """返回普通 triplet token 和两个 knowledge node 的图级旁路。"""
    batch.validate()
    triplet_mask = batch.token_type.eq(TOKEN_TRIPLET) & batch.token_mask
    knowledge_mask = batch.token_type.ge(TOKEN_FP_VIRTUAL) & batch.token_mask
    if torch.any(knowledge_mask.sum(dim=1) != 2):
        raise ValueError("每个图必须恰好有两个 knowledge node")
    knowledge = []
    for index in range(batch.tokens.shape[0]):
        knowledge.append(batch.tokens[index][knowledge_mask[index]].reshape(-1))
    return batch.tokens, triplet_mask, torch.stack(knowledge, dim=0)


def assert_not_pooled_fingerprint(value: Tensor, expected_hidden_dim: int = 768) -> None:
    if value.ndim != 3 or value.shape[-1] != expected_hidden_dim:
        raise ValueError(
            "KPGT token 接口必须是 [B,T,768]；官方 generate_fps 的 [B,2304] 只能作图级基线"
        )

