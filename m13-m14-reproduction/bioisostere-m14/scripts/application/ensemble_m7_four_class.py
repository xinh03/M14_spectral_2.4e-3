#!/usr/bin/env python3
"""平均正式三 seed 的连续 Δ 与已校准四分类概率。"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
PROJECT_ROOT=Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT,PROJECT_ROOT/"src"):
 if str(root) not in sys.path:sys.path.insert(0,str(root))
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json,utc_now
from bioisostere_pipeline.modeling.metrics import classification_metrics,probabilistic_classification_metrics,regression_metrics
NAMES=("delta_lt_minus_1","delta_minus_1_to_0","delta_0_to_1","delta_gt_1")
def finite(value):
 if isinstance(value,dict):return {k:finite(v) for k,v in value.items()}
 if isinstance(value,list):return [finite(v) for v in value]
 if isinstance(value,(float,np.floating)) and not math.isfinite(float(value)):return None
 return value
def main():
 p=argparse.ArgumentParser();p.add_argument("--inputs",type=Path,nargs="+",required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--train",type=Path,default=Path("data/processed/application/m7/support_sets/S300k.parquet"));p.add_argument("--validation",type=Path,default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"));a=p.parse_args()
 tables=[pq.read_table(x) for x in a.inputs];ids=tables[0]["evidence_id"].to_pylist();truth=np.asarray(tables[0]["true_delta_pactivity"]);labels=np.array([NAMES.index(x) for x in tables[0]["true_four_class"].to_pylist()]);mask=~np.asarray(tables[0]["four_class_conflict"])
 for table in tables[1:]:
  if table["evidence_id"].to_pylist()!=ids or not np.array_equal(np.asarray(table["true_delta_pactivity"]),truth):raise RuntimeError("三 seed 预测对齐失败")
 pred=np.mean([np.asarray(t["predicted_delta_pactivity"]) for t in tables],axis=0);prob=np.mean([np.column_stack([np.asarray(t[f"probability_{name}"]) for name in NAMES]) for t in tables],axis=0)
 def metrics(idx):return {"rows":int(len(idx)),"regression":regression_metrics(truth[idx],pred[idx]),"classification":classification_metrics(labels[idx],prob[idx].argmax(1),class_names=NAMES),"probability":probabilistic_classification_metrics(labels[idx],prob[idx],class_names=NAMES)}
 output=a.output.resolve();output.mkdir(parents=True,exist_ok=True);artifact=output/"ensemble_validation_predictions.parquet"
 pq.write_table(pa.table({"evidence_id":ids,"true_delta_pactivity":truth,"predicted_delta_pactivity":pred,"true_four_class":[NAMES[x] for x in labels],"four_class_conflict":~mask,**{f"probability_{name}":prob[:,i] for i,name in enumerate(NAMES)}}),artifact,compression="zstd")
 train=pq.read_table(a.train,columns=["molecule_a_id","molecule_b_id","context_smiles","undirected_replacement"]);validation=pq.read_table(a.validation)
 tm=set(train["molecule_a_id"].to_pylist())|set(train["molecule_b_id"].to_pylist());tc=set(train["context_smiles"].to_pylist());tr=set(train["undirected_replacement"].to_pylist())
 vc={name:validation[name].to_pylist() for name in ["quality_tier","standard_type","molecule_a_id","molecule_b_id","context_smiles","undirected_replacement"]}
 sm={"tier1":np.asarray(vc["quality_tier"])=="Tier1_internal","tier2":np.asarray(vc["quality_tier"])=="Tier2_local_not_Tier1","ki":np.char.upper(np.asarray(vc["standard_type"],dtype=str))=="KI","kd":np.char.upper(np.asarray(vc["standard_type"],dtype=str))=="KD","context_seen":np.asarray([x in tc for x in vc["context_smiles"]]),"context_cold":np.asarray([x not in tc for x in vc["context_smiles"]]),"replacement_seen":np.asarray([x in tr for x in vc["undirected_replacement"]]),"replacement_cold":np.asarray([x not in tr for x in vc["undirected_replacement"]]),"both_molecules_seen":np.asarray([x in tm and y in tm for x,y in zip(vc["molecule_a_id"],vc["molecule_b_id"])]),"one_or_both_molecules_cold":np.asarray([not(x in tm and y in tm) for x,y in zip(vc["molecule_a_id"],vc["molecule_b_id"])]),"exact_delta_zero":truth==0.0}
 report={"schema_version":"1.0.0","created_utc":utc_now(),"method":"equal_weight_mean_of_three_frozen_seeds","inputs":[{"path":str(x.resolve()),"sha256":sha256_file(x)} for x in a.inputs],"all":metrics(np.arange(len(truth))),"classification_nonconflict":metrics(np.flatnonzero(mask)),"slices":{name:metrics(np.flatnonzero(value)) for name,value in sm.items()},"prediction_artifact":{"path":str(artifact),"sha256":sha256_file(artifact)},"test_evaluation":"not_performed_old_test_retired"}
 report=finite(report);atomic_write_json(output/"ensemble_evaluation.json",report);print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
