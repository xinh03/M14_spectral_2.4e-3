#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
DATA_DIR="$PROJECT_ROOT/data/processed/application/m11/full_clean_iid"
CACHE_DIR="$PROJECT_ROOT/data/processed/application/m11/features"
RUN_DIR="$PROJECT_ROOT/results/application/modeling/m11_full_background"
TRAIN_DIR="$RUN_DIR/train"
PYTHON_BIN="$PROJECT_ROOT/.venv-model/bin/python"
RESUME_LOG="$RUN_DIR/resume_training_console.log"

cd "$PROJECT_ROOT"
mkdir -p "$TRAIN_DIR"
exec > >(tee -a "$RESUME_LOG") 2>&1

stage() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

on_error() {
  status=$?
  stage "M11 续训失败，exit_code=$status，line=$1"
  printf '%s\n' "failed exit_code=$status line=$1 utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$RUN_DIR/RESUME_FAILED"
  exit "$status"
}
trap 'on_error $LINENO' ERR

if [[ ! -s "$TRAIN_DIR/last.pt" || ! -s "$TRAIN_DIR/progress.json" ]]; then
  stage "缺少 last.pt 或 progress.json，不能安全续训"
  exit 41
fi

chosen_batch="$(tr -d '[:space:]' < "$RUN_DIR/chosen_batch_size.txt")"
if [[ -z "$chosen_batch" ]]; then
  stage "chosen_batch_size.txt 为空"
  exit 42
fi

stage "从 $TRAIN_DIR/last.pt 恢复 M11，继续使用物理 CUDA 6,7，per-GPU batch=$chosen_batch"
CUDA_VISIBLE_DEVICES=6,7 "$PYTHON_BIN" -m torch.distributed.run \
  --standalone --nproc-per-node=2 "$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py" \
  --train "$DATA_DIR/train_clean.parquet" --validation "$DATA_DIR/validation.parquet" \
  --data-manifest "$DATA_DIR/manifest.json" \
  --graph-cache "$CACHE_DIR/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$CACHE_DIR/topology_fragment.lmdb" \
  --topology-manifest "$CACHE_DIR/topology_fragment.manifest.json" \
  --output "$TRAIN_DIR" --seed 20260802 --epochs 600 --min-epochs 10 --patience 30 \
  --batch-size "$chosen_batch" --eval-batch-size "$chosen_batch" --workers 16 \
  --lr 3e-4 --pretrained-lr-scale 0.3333333333 --weight-decay 1e-4 --dropout 0.1 \
  --model-version m9 --protein-mode pooled --shell-hops 0 --interaction-layers 3 \
  --fragment-cross-layers 1 --protein-latents 16 --lambda-cls 0.2 \
  --sampling-mode uniform --class-weighting inverse --evidence-weighting \
  --resume-checkpoint "$TRAIN_DIR/last.pt"

stage "续训结束；冻结当前 best.pt，并执行既定最终评价"
CUDA_VISIBLE_DEVICES=6 "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/evaluate_m8_four_class.py" \
  --checkpoint "$TRAIN_DIR/best.pt" \
  --train "$DATA_DIR/train_clean.parquet" \
  --calibration "$DATA_DIR/validation.parquet" \
  --validation "$DATA_DIR/test.parquet" \
  --graph-cache "$CACHE_DIR/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$CACHE_DIR/topology_fragment.lmdb" \
  --topology-manifest "$CACHE_DIR/topology_fragment.manifest.json" \
  --output "$RUN_DIR/final_test" --batch-size "$chosen_batch" --workers 16 \
  | tee -a "$RUN_DIR/final_test_console.log"

printf '%s\n' "completed utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RUN_DIR/COMPLETE"
stage "M11 续训与最终评价全部完成"
