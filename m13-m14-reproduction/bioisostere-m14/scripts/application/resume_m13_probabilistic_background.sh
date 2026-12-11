#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
PYTHON_BIN="$PROJECT_ROOT/.venv-model/bin/python"
TRAIN_SCRIPT="$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py"
EVALUATE_SCRIPT="$PROJECT_ROOT/scripts/application/evaluate_m13_multiscenario.py"
DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
RESULT_ROOT="$PROJECT_ROOT/results/application/modeling/m13_probabilistic_cuda6_bs8192"
TRAIN_OUTPUT="$RESULT_ROOT/train"
EVALUATION_OUTPUT="$RESULT_ROOT/test_evaluation"
CHECKPOINT="$TRAIN_OUTPUT/last.pt"

mkdir -p "$TRAIN_OUTPUT" "$EVALUATION_OUTPUT"

stage() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

on_error() {
  status=$?
  stage "M13 续训或 post-hoc 测试失败，exit_code=$status，line=$1"
  printf '%s\n' "failed exit_code=$status line=$1 utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$RESULT_ROOT/RESUME_FAILED"
  exit "$status"
}
trap 'on_error $LINENO' ERR

if [[ ! -s "$CHECKPOINT" || ! -s "$TRAIN_OUTPUT/progress.json" ]]; then
  stage "缺少 last.pt 或 progress.json，不能安全恢复"
  exit 41
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export OMP_NUM_THREADS="1"
export TOKENIZERS_PARALLELISM="false"
export CUDA_VISIBLE_DEVICES="6"

stage "从 last.pt 恢复 M13-A2-CUDA6-BS8192；物理 CUDA 6 单卡；train batch 8192；eval batch 4096"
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
  --lambda-cls 0 \
  --regression-kd-weight 0.35 \
  --classification-kd-weight 0.5 \
  --sampling-mode uniform \
  --class-weighting none \
  --evidence-weighting \
  --sigma-floor 0.05 \
  --initial-sigma 0.40 \
  --resume-checkpoint "$CHECKPOINT"

FINAL_CHECKPOINT="$TRAIN_OUTPUT/best.pt"
if [[ ! -s "$FINAL_CHECKPOINT" ]]; then
  stage "续训结束但缺少非空 best.pt"
  exit 42
fi

stage "续训完成；在已打开 M12 test 上执行 post-hoc M13 评价"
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
  --authorize-posthoc-test

printf '%s\n' "completed utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULT_ROOT/COMPLETE"
stage "M13 续训与 post-hoc 测试全部完成"
