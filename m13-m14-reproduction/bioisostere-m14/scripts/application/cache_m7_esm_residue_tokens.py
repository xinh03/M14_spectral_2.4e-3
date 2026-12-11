#!/usr/bin/env python3
"""用冻结 ESM-2 t12/35M 为 M7 序列生成重叠窗口残基 token。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT=Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT,PROJECT_ROOT/"src"):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json,source_merkle_manifest,utc_now
from bioisostere_pipeline.modeling.m7_protein_cache import ESMResidueTokenCache


def windows(sequence:str,size:int=1022,overlap:int=128):
    if len(sequence)<=size:return [(0,sequence)]
    starts=list(range(0,len(sequence)-size+1,size-overlap))
    if starts[-1]+size<len(sequence):starts.append(len(sequence)-size)
    return [(start,sequence[start:start+size]) for start in starts]


def main():
    parser=argparse.ArgumentParser(description="缓存 M7 ESM residue token")
    parser.add_argument("--inputs",type=Path,nargs="+",default=[Path("data/processed/application/m7/support_sets/S300k.parquet"),Path("data/processed/application/m7/support_sets/inner_calibration.parquet"),Path("data/processed/application/m7/support_sets/inner_validation.parquet")])
    parser.add_argument("--model",type=Path,default=Path("models/pretrained/esm2_t12_35M_UR50D"))
    parser.add_argument("--output",type=Path,default=Path("data/processed/application/m7/features/esm2_residue_tokens.lmdb"))
    parser.add_argument("--batch-windows",type=int,default=32)
    args=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("ESM residue cache 要求 CUDA")
    sequences={}; inputs=[]
    for p in args.inputs:
        path=p.resolve(); table=pq.read_table(path,columns=["sequence_sha256","protein_sequence"])
        for sha,seq in zip(table["sequence_sha256"].to_pylist(),table["protein_sequence"].to_pylist()):
            old=sequences.setdefault(str(sha),str(seq))
            if old!=str(seq):raise RuntimeError("相同 sequence SHA 对应不同序列")
        inputs.append({"path":str(path),"sha256":sha256_file(path),"rows":table.num_rows})
    tokenizer=AutoTokenizer.from_pretrained(args.model.resolve(),local_files_only=True)
    model=AutoModel.from_pretrained(args.model.resolve(),local_files_only=True).cuda().eval().requires_grad_(False)
    started=time.time(); output=args.output.resolve()
    with ESMResidueTokenCache(output,readonly=False) as cache,torch.inference_mode():
        for sequence_index,(sha,sequence) in enumerate(sorted(sequences.items())):
            chunks=windows(sequence); total=torch.zeros((len(sequence),480),dtype=torch.float32)
            counts=torch.zeros((len(sequence),1),dtype=torch.float32)
            for begin in range(0,len(chunks),args.batch_windows):
                batch=chunks[begin:begin+args.batch_windows]; encoded=tokenizer([x[1] for x in batch],return_tensors="pt",padding=True,add_special_tokens=True)
                encoded={key:value.cuda(non_blocking=True) for key,value in encoded.items()}
                hidden=model(**encoded).last_hidden_state.float().cpu()
                lengths=encoded["attention_mask"].sum(1).cpu().tolist()
                for row,((start,text),token_length) in enumerate(zip(batch,lengths)):
                    residue=hidden[row,1:int(token_length)-1]
                    if residue.shape[0]!=len(text):raise RuntimeError("ESM tokenizer 残基长度不守恒")
                    total[start:start+len(text)]+=residue;counts[start:start+len(text)]+=1
            if not torch.all(counts>0):raise RuntimeError("ESM 重叠窗口存在未覆盖残基")
            cache.put(sha,total/counts)
            if sequence_index%100==0:print(json.dumps({"sequence":sequence_index,"cached":cache.count()}),flush=True)
        count=cache.count()
    if count!=len(sequences):raise RuntimeError(f"ESM cache 数量不一致：{count}!={len(sequences)}")
    model_tree=source_merkle_manifest([args.model])
    manifest={"schema_version":"1.0.0","created_utc":utc_now(),"inputs":inputs,"model":str(args.model.resolve()),
        "model_tree_sha256":model_tree["sha256"],"output":str(output),"entries":count,"unique_sequences":len(sequences),
        "token_dimension":480,"storage_dtype":"float16","window_size":1022,"window_overlap":128,
        "length_min":min(map(len,sequences.values())),"length_max":max(map(len,sequences.values())),
        "elapsed_seconds":time.time()-started,"physical_cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")}
    target=output.parent/"esm2_residue_tokens.manifest.json";atomic_write_json(target,manifest)
    print(json.dumps({**manifest,"manifest":str(target),"manifest_sha256":sha256_file(target)},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
