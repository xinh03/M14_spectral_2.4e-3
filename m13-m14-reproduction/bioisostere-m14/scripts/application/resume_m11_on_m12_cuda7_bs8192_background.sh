#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
PYTHON_BIN="$PROJECT_ROOT/.venv-model/bin/python"
TRAIN_SCRIPT="$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py"
EVALUATE_SCRIPT="$PROJECT_ROOT/scripts/application/evaluate_m8_four_class.py"
DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
RESULT_ROOT="$PROJECT_ROOT/results/application/modeling/m11_on_m12_cuda7_bs8192"
TRAIN_OUTPUT="$RESULT_ROOT/train"
EVALUATION_OUTPUT="$RESULT_ROOT/test_evaluation"
CHECKPOINT="$TRAIN_OUTPUT/last.pt"

mkdir -p "$TRAIN_OUTPUT" "$EVALUATION_OUTPUT"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export CUDA_VISIBLE_DEVICES="7"
export OMP_NUM_THREADS="1"
export TOKENIZERS_PARALLELISM="false"

stage() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

on_error() {
  status=$?
  stage "M11-on-M12 续训或测试失败，exit_code=$status，line=$1"
  printf '%s\n' "failed exit_code=$status line=$1 utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$RESULT_ROOT/RESUME_FAILED"
  exit "$status"
}
trap 'on_error $LINENO' ERR

if [[ ! -s "$CHECKPOINT" || ! -s "$TRAIN_OUTPUT/progress.json" ]]; then
  stage "缺少 last.pt 或 progress.json，不能安全恢复"
  exit 41
fi

stage "从 last.pt 恢复 M11-on-M12；物理 CUDA 7；batch=8192"
"$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nproc-per-node=1 \
  "$TRAIN_SCRIPT" \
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
  --batch-size 8192 \
  --eval-batch-size 8192 \
  --workers 16 \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --dropout 0.1 \
  --model-version m9 \
  --protein-mode pooled \
  --shell-hops 2 \
  --interaction-layers 3 \
  --fragment-cross-layers 1 \
  --protein-latents 16 \
  --lambda-cls 0.2 \
  --sampling-mode uniform \
  --class-weighting inverse \
  --evidence-weighting \
  --resume-checkpoint "$CHECKPOINT"

FINAL_CHECKPOINT="$TRAIN_OUTPUT/best_joint.pt"
if [[ ! -s "$FINAL_CHECKPOINT" ]]; then
  stage "续训结束但缺少非空 best_joint.pt"
  exit 42
fi

stage "续训完成；固定 best_joint.pt 执行 M12 frozen test"
"$PYTHON_BIN" "$EVALUATE_SCRIPT" \
  --checkpoint "$FINAL_CHECKPOINT" \
  --train "$DATA_ROOT/train_clean.parquet" \
  --calibration "$DATA_ROOT/validation.parquet" \
  --validation "$DATA_ROOT/test.parquet" \
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb" \
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json" \
  --output "$EVALUATION_OUTPUT" \
  --batch-size 8192 \
  --workers 16

printf '%s\n' "completed utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULT_ROOT/COMPLETE"
stage "M11-on-M12 续训与冻结测试全部完成"
