#!/usr/bin/env python3
"""在同一 M7 支持/验证集上评价无学习和 train-only lookup 基线。"""

from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import duckdb,numpy as np
PROJECT_ROOT=Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT,PROJECT_ROOT/"src"):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_lifecycle import atomic_write_json,utc_now
from bioisostere_pipeline.modeling.metrics import classification_metrics,regression_metrics

NAMES=("delta_lt_minus_1","delta_minus_1_to_0","delta_0_to_1","delta_gt_1")
def labels(delta):return np.select([delta<-1,delta<0,delta<=1],[0,1,2],default=3).astype(np.int64)
def finite(value):
 if isinstance(value,dict):return {k:finite(v) for k,v in value.items()}
 if isinstance(value,list):return [finite(v) for v in value]
 if isinstance(value,(float,np.floating)) and not math.isfinite(float(value)):return None
 return value
def main():
 p=argparse.ArgumentParser();p.add_argument("--train",type=Path,default=Path("data/processed/application/m7/support_sets/S300k.parquet"));p.add_argument("--validation",type=Path,default=Path("data/processed/application/m7/support_sets/inner_validation.parquet"));p.add_argument("--output",type=Path,default=Path("results/application/modeling/m7_graphmvp_cross_attention_4class/baselines_S300k.json"));a=p.parse_args()
 c=duckdb.connect();c.execute("set threads=16");train=str(a.train.resolve());val=str(a.validation.resolve())
 y=np.asarray(c.execute(f"select delta_pactivity from read_parquet('{val}') order by evidence_id").fetchnumpy()["delta_pactivity"])
 ycls=labels(y); results={}
 specs={
  "endpoint_mean":"select v.evidence_id,coalesce(g.med,e.med) pred,g.med is not null covered from read_parquet('{v}') v left join (select standard_type,median(delta_pactivity) med from read_parquet('{t}') group by 1) e using(standard_type) left join (select 1 dummy,null::double med) g on false order by v.evidence_id",
  "context_lookup":"select v.evidence_id,coalesce(g.med,e.med) pred,g.med is not null covered from read_parquet('{v}') v left join (select standard_type,median(delta_pactivity) med from read_parquet('{t}') group by 1) e using(standard_type) left join (select standard_type,context_smiles,median(delta_pactivity) med from read_parquet('{t}') group by 1,2) g using(standard_type,context_smiles) order by v.evidence_id",
  "replacement_lookup":"select v.evidence_id,coalesce(g.med,e.med) pred,g.med is not null covered from read_parquet('{v}') v left join (select standard_type,median(delta_pactivity) med from read_parquet('{t}') group by 1) e using(standard_type) left join (select standard_type,undirected_replacement,median(delta_pactivity) med from read_parquet('{t}') group by 1,2) g using(standard_type,undirected_replacement) order by v.evidence_id",
  "molecule_pair_lookup":"select v.evidence_id,coalesce(g.med,e.med) pred,g.med is not null covered from read_parquet('{v}') v left join (select standard_type,median(delta_pactivity) med from read_parquet('{t}') group by 1) e using(standard_type) left join (select standard_type,molecule_a_id,molecule_b_id,median(delta_pactivity) med from read_parquet('{t}') group by 1,2,3) g using(standard_type,molecule_a_id,molecule_b_id) order by v.evidence_id",
 }
 for name,query in specs.items():
  out=c.execute(query.format(t=train,v=val)).fetchnumpy();pred=np.asarray(out["pred"]);covered=np.asarray(out["covered"])
  results[name]={"coverage_rows":int(covered.sum()),"coverage_fraction":float(covered.mean()),"regression":regression_metrics(y,pred),"four_class_from_regression":classification_metrics(ycls,labels(pred),class_names=NAMES)}
 counts=np.bincount(labels(np.asarray(c.execute(f"select delta_pactivity from read_parquet('{train}') where not four_class_conflict").fetchnumpy()["delta_pactivity"])),minlength=4)
 majority=int(counts.argmax());pred_cls=np.full(len(y),majority)
 results["train_majority_four_class"]={"train_counts":counts.tolist(),"majority_class":NAMES[majority],"classification":classification_metrics(ycls,pred_cls,class_names=NAMES)}
 c.close();report={"schema_version":"1.0.0","created_utc":utc_now(),"train":str(a.train.resolve()),"train_sha256":sha256_file(a.train),"validation":str(a.validation.resolve()),"validation_sha256":sha256_file(a.validation),"results":results,"test_evaluation":"not_performed_old_test_retired"}
 report=finite(report);atomic_write_json(a.output,report);print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
