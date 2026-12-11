#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
PYTHON_BIN="$PROJECT_ROOT/.venv-model/bin/python"
TRAIN_SCRIPT="$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py"
DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
TRAIN_OUTPUT="$PROJECT_ROOT/results/application/modeling/m13_probabilistic_dev/train"
M13_CUDA_DEVICES="${M13_CUDA_DEVICES:-6,7}"

mkdir -p "$TRAIN_OUTPUT"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export CUDA_VISIBLE_DEVICES="$M13_CUDA_DEVICES"
export OMP_NUM_THREADS="1"
export TOKENIZERS_PARALLELISM="false"

# 这是 development-only 入口：只使用 train/validation，不读取已打开的 M12 test。
"$PYTHON_BIN" -m torch.distributed.run \
  --standalone \
  --nproc-per-node=2 \
  "$TRAIN_SCRIPT" \
  --train "$DATA_ROOT/train_clean.parquet" \
  --validation "$DATA_ROOT/validation.parquet" \
  --data-manifest "$DATA_ROOT/manifest.json" \
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb" \
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json" \
  --output "$TRAIN_OUTPUT" \
  --seed 20260813 \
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
  --lambda-cls 0 \
  --regression-kd-weight 0.35 \
  --sampling-mode uniform \
  --class-weighting none \
  --evidence-weighting \
  --sigma-floor 0.05 \
  --initial-sigma 0.40

echo "M13 development training completed. Frozen M12 test was not read."
