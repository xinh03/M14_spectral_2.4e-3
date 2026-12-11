#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
PYTHON_BIN="$PROJECT_ROOT/.venv-model/bin/python"
DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
RESULT_ROOT="$PROJECT_ROOT/results/application/modeling/m12_endpoint_aware_full"
TRAIN_OUTPUT="$RESULT_ROOT/train"
EVALUATION_OUTPUT="$RESULT_ROOT/test_evaluation"
CHECKPOINT="$TRAIN_OUTPUT/last.pt"
EVALUATE_SCRIPT="$PROJECT_ROOT/scripts/application/evaluate_m12_multiscenario.py"

mkdir -p "$TRAIN_OUTPUT" "$EVALUATION_OUTPUT"

stage() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

on_error() {
  status=$?
  stage "M12 续训或冻结测试失败，exit_code=$status，line=$1"
  printf '%s\n' "failed exit_code=$status line=$1 utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$RESULT_ROOT/RESUME_FAILED"
  exit "$status"
}
trap 'on_error $LINENO' ERR

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "缺少可恢复的 M12 last.pt：$CHECKPOINT" >&2
  exit 1
fi
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export CUDA_VISIBLE_DEVICES="6,7"
export OMP_NUM_THREADS="1"
export TOKENIZERS_PARALLELISM="false"

stage "从 last.pt 恢复 M12；物理 CUDA 6,7；最大600 epoch；patience 30"
"$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nproc-per-node=2 \
  "$PROJECT_ROOT/scripts/application/train_m12_endpoint_aware.py" \
  --train "$DATA_ROOT/train_clean.parquet" \
  --validation "$DATA_ROOT/validation.parquet" \
  --data-manifest "$DATA_ROOT/manifest.json" \
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb" \
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json" \
  --output "$TRAIN_OUTPUT" \
  --seed 20260803 \
  --epochs 600 \
  --min-epochs 10 \
  --patience 30 \
  --batch-size 4096 \
  --eval-batch-size 4096 \
  --workers 16 \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --dropout 0.1 \
  --protein-mode pooled \
  --shell-hops 2 \
  --interaction-layers 3 \
  --fragment-cross-layers 1 \
  --protein-latents 16 \
  --lambda-cls 0.2 \
  --regression-kd-weight 0.35 \
  --classification-kd-weight 0.5 \
  --sampling-mode uniform \
  --class-weighting inverse \
  --evidence-weighting \
  --resume-checkpoint "$CHECKPOINT"

FINAL_CHECKPOINT="$TRAIN_OUTPUT/best_joint.pt"
if [[ ! -s "$FINAL_CHECKPOINT" ]]; then
  stage "续训结束但缺少非空 best_joint.pt"
  exit 2
fi

stage "续训完成；固定 best_joint.pt 并执行一次性 M12 test"
export CUDA_VISIBLE_DEVICES="6"
"$PYTHON_BIN" "$EVALUATE_SCRIPT" \
  --checkpoint "$FINAL_CHECKPOINT" \
  --manifest "$DATA_ROOT/manifest.json" \
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb" \
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json" \
  --output "$EVALUATION_OUTPUT" \
  --batch-size 1024 \
  --workers 16 \
  --bootstrap-resamples 200 \
  --authorize-test

printf '%s\n' "completed utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULT_ROOT/COMPLETE"
stage "M12 续训与冻结测试全部完成"
