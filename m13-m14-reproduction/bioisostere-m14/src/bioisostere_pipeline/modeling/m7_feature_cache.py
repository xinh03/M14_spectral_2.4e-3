"""M7 GraphMVP 节点 token 的只读 LMDB 缓存。"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import lmdb
import numpy as np
import torch


M7_GRAPH_CACHE_SCHEMA_VERSION = "1.0.0"


def smiles_cache_key(smiles: str) -> bytes:
    return hashlib.sha256(smiles.encode("utf-8")).digest()


def pack_graphmvp_tokens(tokens: torch.Tensor) -> bytes:
    array = tokens.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()
    if array.ndim != 2 or array.shape[1] != 300 or not 0 < array.shape[0] < 65536:
        raise ValueError(f"GraphMVP token 形状非法：{array.shape}")
    return struct.pack("<H", array.shape[0]) + array.tobytes(order="C")


def unpack_graphmvp_tokens(payload: bytes) -> torch.Tensor:
    if len(payload) < 2:
        raise ValueError("GraphMVP cache payload 截断")
    count = struct.unpack("<H", payload[:2])[0]
    expected = 2 + count * 300 * 2
    if count == 0 or len(payload) != expected:
        raise ValueError(f"GraphMVP cache payload 长度非法：{len(payload)} != {expected}")
    # copy 避免 torch 持有 LMDB 事务生命周期之外的只读 buffer。
    array = np.frombuffer(payload, dtype=np.float16, offset=2).reshape(count, 300).copy()
    return torch.from_numpy(array)


class GraphMVPTokenCache:
    def __init__(self, path: str | Path, *, readonly: bool = True, map_size: int = 16 * 1024**3):
        self.path = Path(path).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.environment = lmdb.open(
            str(self.path), readonly=readonly, lock=not readonly, readahead=False,
            meminit=False, subdir=True, map_size=map_size, max_readers=1024,
        )
        self.readonly = readonly

    def get(self, smiles: str) -> torch.Tensor:
        with self.environment.begin(write=False) as transaction:
            payload = transaction.get(smiles_cache_key(smiles))
        if payload is None:
            raise KeyError(f"GraphMVP cache 缺少 SMILES：{smiles}")
        return unpack_graphmvp_tokens(payload)

    def put_many(self, records: list[tuple[str, torch.Tensor]]) -> None:
        if self.readonly:
            raise RuntimeError("只读 GraphMVP cache 不能写入")
        with self.environment.begin(write=True) as transaction:
            for smiles, tokens in records:
                key = smiles_cache_key(smiles)
                payload = pack_graphmvp_tokens(tokens)
                if not transaction.put(key, payload, overwrite=False):
                    previous = transaction.get(key)
                    if previous != payload:
                        old = unpack_graphmvp_tokens(previous).float()
                        new = unpack_graphmvp_tokens(payload).float()
                        if old.shape != new.shape or not torch.allclose(old, new, rtol=2e-3, atol=2e-3):
                            maximum = float((old - new).abs().max()) if old.shape == new.shape else float("inf")
                            raise RuntimeError(f"SMILES 哈希碰撞或缓存数值不一致，max_abs={maximum}")

    def count(self) -> int:
        with self.environment.begin(write=False) as transaction:
            return int(transaction.stat()["entries"])

    def close(self) -> None:
        self.environment.close()

    def __enter__(self) -> "GraphMVPTokenCache":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
