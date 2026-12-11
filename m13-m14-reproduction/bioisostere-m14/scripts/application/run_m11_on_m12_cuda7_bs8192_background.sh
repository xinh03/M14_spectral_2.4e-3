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
  stage "M11-on-M12 训练或测试失败，exit_code=$status，line=$1"
  printf '%s\n' "failed exit_code=$status line=$1 utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$RESULT_ROOT/FAILED"
  exit "$status"
}
trap 'on_error $LINENO' ERR

if [[ -e "$RESULT_ROOT/COMPLETE" ]]; then
  stage "任务已经完成，拒绝覆盖已有结果"
  exit 40
fi
if [[ -s "$TRAIN_OUTPUT/last.pt" ]]; then
  stage "发现已有 last.pt；初始运行脚本拒绝覆盖，请使用 resume_m11_on_m12_cuda7_bs8192_background.sh"
  exit 41
fi

stage "启动 M11-on-M12；物理 CUDA 7；单卡；batch=8192；600 epochs；patience 30"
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
  --evidence-weighting

FINAL_CHECKPOINT="$TRAIN_OUTPUT/best_joint.pt"
if [[ ! -s "$FINAL_CHECKPOINT" ]]; then
  stage "训练结束但缺少非空 best_joint.pt"
  exit 42
fi

stage "训练完成；固定 best_joint.pt，在物理 CUDA 7 上执行 M12 frozen test"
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
stage "M11-on-M12 训练与冻结测试全部完成"

