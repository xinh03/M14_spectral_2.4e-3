#!/usr/bin/env python3
"""校准并分切片评价 M7 四分类+连续回归 checkpoint。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "scripts" / "application"):
    if str(root) not in sys.path: sys.path.insert(0, str(root))

from train_m7_graphmvp_cross_attention import (
    FOUR_CLASS_NAMES, M7Dataset, collate, device_batch, model_batch,
)
from bioisostere_pipeline.modeling.cross_attention_model import M7GraphMVPCrossAttentionDelta
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json, utc_now
from bioisostere_pipeline.modeling.metrics import (
    classification_metrics, probabilistic_classification_metrics, regression_metrics,
)


def json_finite(value: Any) -> Any:
    if isinstance(value, dict): return {key: json_finite(item) for key,item in value.items()}
    if isinstance(value, list): return [json_finite(item) for item in value]
    if isinstance(value, (float,np.floating)) and not math.isfinite(float(value)): return None
    if isinstance(value, np.integer): return int(value)
    return value


@torch.inference_mode()
def infer(model, dataset: M7Dataset, batch_size: int, workers: int, device: torch.device) -> dict[str, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        collate_fn=collate, persistent_workers=workers > 0, pin_memory=True)
    truth=[]; labels=[]; masks=[]; prediction=[]; logits=[]
    model.eval()
    for batch in loader:
        batch=device_batch(batch,device)
        # 正式指标固定 fp32，避免不同 DDP rank/padding 批形状引起 bf16 约千分位漂移。
        for key,value in list(batch.items()):
            if isinstance(value,torch.Tensor) and value.dtype in (torch.float16,torch.bfloat16):
                batch[key]=value.float()
        output=model(model_batch(batch))
        truth.extend(batch["delta"].cpu().tolist()); labels.extend(batch["class_label"].cpu().tolist())
        masks.extend(batch["class_mask"].cpu().tolist()); prediction.extend(output.regression.float().cpu().tolist())
        logits.extend(output.logits.float().cpu().tolist())
    return {"truth":np.asarray(truth),"labels":np.asarray(labels),"class_mask":np.asarray(masks,dtype=bool),
            "prediction":np.asarray(prediction),"logits":np.asarray(logits)}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str,float]]:
    x=torch.tensor(logits,dtype=torch.float64); y=torch.tensor(labels,dtype=torch.long)
    raw=float(F.cross_entropy(x,y))
    log_temperature=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([log_temperature],lr=0.1,max_iter=100,line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad(); loss=F.cross_entropy(x/torch.exp(log_temperature),y); loss.backward(); return loss
    optimizer.step(closure)
    temperature=float(torch.exp(log_temperature).clamp(0.05,20.0))
    calibrated=float(F.cross_entropy(x/temperature,y))
    return temperature,{"before_nll":raw,"after_nll":calibrated}


def metrics_for(indices: np.ndarray, values: dict[str,np.ndarray], probabilities: np.ndarray) -> dict[str,Any]:
    y=values["truth"][indices]; p=values["prediction"][indices]; label=values["labels"][indices]
    prob=probabilities[indices]
    return {"rows":int(len(indices)),"regression":regression_metrics(y,p),
            "classification":classification_metrics(label,prob.argmax(1),class_names=FOUR_CLASS_NAMES),
            "probability":probabilistic_classification_metrics(label,prob,class_names=FOUR_CLASS_NAMES)}


def main() -> None:
    parser=argparse.ArgumentParser(description="评价 M7 四分类 checkpoint")
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--train",type=Path,default=Path("data/processed/application/m7/support_sets/S300k.parquet"))
    parser.add_argument("--calibration",type=Path,default=Path("data/processed/application/m7/support_sets/inner_calibration.parquet"))
    parser.add_argument("--validation",type=Path,default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"))
    parser.add_argument("--graph-cache",type=Path,default=Path("data/processed/application/m7/features/graphmvp_tokens.lmdb"))
    parser.add_argument("--esm-cache",type=Path,default=Path("data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"))
    parser.add_argument("--protein-residue-cache",type=Path,default=Path("data/processed/application/m7/features/esm2_residue_tokens.lmdb"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--batch-size",type=int,default=512); parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("评价要求 CUDA")
    device=torch.device("cuda:0"); checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    config=checkpoint["config"]
    model=M7GraphMVPCrossAttentionDelta(local_edit_dim=256,dimension=384,cross_layers=int(config["cross_layers"]),
        heads=8,dropout=float(config["dropout"]),protein_latent_count=int(config["protein_latents"]),
        protein_layers=2,class_count=4,hybrid_protein=str(config.get("protein_mode","pooled"))=="hybrid").to(device)
    model.load_state_dict(checkpoint["model"],strict=True); model.eval()
    protein_mode=str(config.get("protein_mode","pooled"))
    dataset_kwargs={"protein_mode":protein_mode,"protein_residue_cache_path":args.protein_residue_cache}
    calibration=M7Dataset(args.calibration,args.esm_cache,args.graph_cache,**dataset_kwargs)
    validation=M7Dataset(args.validation,args.esm_cache,args.graph_cache,**dataset_kwargs)
    started=time.time(); cal=infer(model,calibration,args.batch_size,args.workers,device)
    val=infer(model,validation,args.batch_size,args.workers,device)
    weights=np.asarray(checkpoint["class_weights"],dtype=np.float64)
    cal_prior=cal["logits"]-np.log(weights)[None,:]
    val_prior=val["logits"]-np.log(weights)[None,:]
    cal_mask=cal["class_mask"]
    temperature,temp_fit=fit_temperature(cal_prior[cal_mask],cal["labels"][cal_mask])
    raw_prob=torch.softmax(torch.tensor(val["logits"]),-1).numpy()
    prior_prob=torch.softmax(torch.tensor(val_prior),-1).numpy()
    calibrated_prob=torch.softmax(torch.tensor(val_prior/temperature),-1).numpy()
    all_indices=np.arange(len(validation)); clean_indices=np.flatnonzero(val["class_mask"])
    train_table=pq.read_table(args.train,columns=["molecule_a_id","molecule_b_id","context_smiles","undirected_replacement"])
    seen_molecules=set(train_table["molecule_a_id"].to_pylist())|set(train_table["molecule_b_id"].to_pylist())
    seen_contexts=set(train_table["context_smiles"].to_pylist()); seen_replacements=set(train_table["undirected_replacement"].to_pylist())
    columns=validation.columns
    slice_masks:dict[str,np.ndarray]={
        "all":np.ones(len(validation),dtype=bool),
        "classification_nonconflict":val["class_mask"],
        "tier1":np.asarray(columns["quality_tier"])=="Tier1_internal",
        "tier2":np.asarray(columns["quality_tier"])=="Tier2_local_not_Tier1",
        "ki":np.char.upper(np.asarray(columns["standard_type"],dtype=str))=="KI",
        "kd":np.char.upper(np.asarray(columns["standard_type"],dtype=str))=="KD",
        "replacement_seen":np.asarray([x in seen_replacements for x in columns["undirected_replacement"]]),
        "replacement_cold":np.asarray([x not in seen_replacements for x in columns["undirected_replacement"]]),
        "context_seen":np.asarray([x in seen_contexts for x in columns["context_smiles"]]),
        "context_cold":np.asarray([x not in seen_contexts for x in columns["context_smiles"]]),
        "both_molecules_seen":np.asarray([a in seen_molecules and b in seen_molecules for a,b in zip(columns["molecule_a_id"],columns["molecule_b_id"])]),
        "one_or_both_molecules_cold":np.asarray([not(a in seen_molecules and b in seen_molecules) for a,b in zip(columns["molecule_a_id"],columns["molecule_b_id"])]),
        "exact_delta_zero":val["truth"]==0.0,
    }
    for index,name in enumerate(FOUR_CLASS_NAMES): slice_masks[f"true_class_{name}"]=val["labels"]==index
    slices={name:metrics_for(np.flatnonzero(mask),val,calibrated_prob) for name,mask in slice_masks.items() if mask.sum()>=2}
    raw=metrics_for(clean_indices,val,raw_prob); prior=metrics_for(clean_indices,val,prior_prob)
    calibrated=metrics_for(clean_indices,val,calibrated_prob)
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    prediction_table=pa.table({
        "evidence_id":columns["evidence_id"],"true_delta_pactivity":val["truth"],"predicted_delta_pactivity":val["prediction"],
        "true_four_class":columns["activity_four_class"],"four_class_conflict":columns["four_class_conflict"],
        **{f"probability_{name}":calibrated_prob[:,i] for i,name in enumerate(FOUR_CLASS_NAMES)},
    })
    prediction_path=output/"validation_predictions.parquet"; pq.write_table(prediction_table,prediction_path,compression="zstd")
    report={"schema_version":"1.0.0","created_utc":utc_now(),"status":"completed",
        "checkpoint":str(args.checkpoint.resolve()),"checkpoint_sha256":sha256_file(args.checkpoint),
        "train":{"path":str(args.train.resolve()),"sha256":sha256_file(args.train),"rows":train_table.num_rows},
        "calibration":{"path":str(args.calibration.resolve()),"sha256":sha256_file(args.calibration),"rows":len(calibration),
                       "nonconflict_rows":int(cal_mask.sum()),"temperature":temperature,"temperature_fit":temp_fit},
        "validation":{"path":str(args.validation.resolve()),"sha256":sha256_file(args.validation),"rows":len(validation),
                      "raw_nonconflict":raw,"prior_corrected_nonconflict":prior,"calibrated_nonconflict":calibrated,
                      "slices_calibrated":slices},
        "prediction_artifact":{"path":str(prediction_path),"sha256":sha256_file(prediction_path)},
        "elapsed_seconds":time.time()-started,"test_evaluation":"not_performed_old_test_retired",
        "inference_precision":"fp32",
        "zero_boundary_note_zh":"Δ=0 按用户定义进入 0≤Δ≤1；该点在方向交换下不是严格四类置换闭包，已单列 exact_delta_zero。"}
    report=json_finite(report)
    atomic_write_json(output/"evaluation.json",report)
    print(json.dumps({"output":str(output/"evaluation.json"),"temperature":temperature,
        "validation_r2":calibrated["regression"]["r2"],"validation_mae":calibrated["regression"]["mae"],
        "validation_mcc":calibrated["classification"]["mcc"],"validation_macro_f1":calibrated["classification"]["macro_f1"],
        "prediction_sha256":sha256_file(prediction_path)},ensure_ascii=False,indent=2))


if __name__=="__main__": main()
