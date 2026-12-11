"""M7 ESM-2 残基 token 的 LMDB 存储格式。"""

from __future__ import annotations

import struct
from pathlib import Path

import lmdb
import numpy as np
import torch


def pack_residue_tokens(tokens: torch.Tensor) -> bytes:
    array=tokens.detach().cpu().to(torch.float16).contiguous().numpy()
    if array.ndim!=2 or array.shape[1]!=480 or array.shape[0]<=0: raise ValueError(f"ESM token 形状非法：{array.shape}")
    return struct.pack("<I",array.shape[0])+array.tobytes(order="C")


def unpack_residue_tokens(payload: bytes) -> torch.Tensor:
    if len(payload)<4: raise ValueError("ESM cache payload 截断")
    count=struct.unpack("<I",payload[:4])[0]; expected=4+count*480*2
    if count==0 or len(payload)!=expected: raise ValueError(f"ESM cache payload 长度非法：{len(payload)}!={expected}")
    return torch.from_numpy(np.frombuffer(payload,dtype=np.float16,offset=4).reshape(count,480).copy())


class ESMResidueTokenCache:
    def __init__(self,path:str|Path,*,readonly:bool=True,map_size:int=32*1024**3):
        self.path=Path(path).resolve(); self.path.mkdir(parents=True,exist_ok=True)
        self.environment=lmdb.open(str(self.path),readonly=readonly,lock=not readonly,readahead=False,
            meminit=False,subdir=True,map_size=map_size,max_readers=1024)
        self.readonly=readonly
        # 数据集中同一蛋白序列会对应大量分子对。每个 DataLoader worker 只
        # 解码一次，避免对每条 evidence 重复 LMDB 读取和 float16 反序列化。
        self._tensor_cache: dict[str, torch.Tensor] = {}
    def get(self,sequence_sha256:str)->torch.Tensor:
        cached=self._tensor_cache.get(sequence_sha256)
        if cached is not None:return cached
        with self.environment.begin(write=False) as tx: payload=tx.get(sequence_sha256.encode("ascii"))
        if payload is None: raise KeyError(f"ESM residue cache 缺少：{sequence_sha256}")
        value=unpack_residue_tokens(payload)
        self._tensor_cache[sequence_sha256]=value
        return value
    def put(self,sequence_sha256:str,tokens:torch.Tensor)->None:
        if self.readonly: raise RuntimeError("只读 ESM cache 不能写")
        payload=pack_residue_tokens(tokens)
        with self.environment.begin(write=True) as tx:
            previous=tx.get(sequence_sha256.encode("ascii"))
            if previous is not None and previous!=payload:
                old=unpack_residue_tokens(previous).float(); new=unpack_residue_tokens(payload).float()
                if old.shape!=new.shape or not torch.allclose(old,new,rtol=3e-3,atol=3e-3):
                    raise RuntimeError("同一序列的 ESM residue token 不一致")
            elif previous is None: tx.put(sequence_sha256.encode("ascii"),payload)
    def count(self)->int:
        with self.environment.begin(write=False) as tx:return int(tx.stat()["entries"])
    def close(self):self._tensor_cache.clear();self.environment.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
