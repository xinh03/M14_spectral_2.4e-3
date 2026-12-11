#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?set PROJECT_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:?set PYTHON_BIN}"
EPOCHS="${EPOCHS:-80}"
SMOKE_ROWS="${SMOKE_ROWS:-0}"
MEAN_MSE_WEIGHT="${MEAN_MSE_WEIGHT:-0.0}"
REGRESSION_KD_WEIGHT="${REGRESSION_KD_WEIGHT:-0.35}"
BATCH_SIZE="${BATCH_SIZE:-8192}"
SEED="${SEED:-20260803}"
KD_RESIDUAL_ADAPTER_DIM="${KD_RESIDUAL_ADAPTER_DIM:-0}"
KD_HUBER_DELTA="${KD_HUBER_DELTA:-0.5}"
KD_MEAN_MSE_WEIGHT="${KD_MEAN_MSE_WEIGHT:-0.0}"

DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
ESM_CACHE="$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "output already exists: $OUTPUT_ROOT" >&2
  exit 40
fi
mkdir -p "$OUTPUT_ROOT/train"

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader > "$OUTPUT_ROOT/gpu.txt"
sha256sum \
  "$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py" \
  "$PROJECT_ROOT/src/bioisostere_pipeline/modeling/endpoint_tasks.py" \
  "$PROJECT_ROOT/src/bioisostere_pipeline/modeling/bidirectional_fragment_model.py" \
  "$DATA_ROOT/manifest.json" \
  > "$OUTPUT_ROOT/source_and_split_sha256.txt"

smoke=()
if [[ "$SMOKE_ROWS" -gt 0 ]]; then
  smoke=(--smoke-rows "$SMOKE_ROWS")
fi

cd "$PROJECT_ROOT"
/usr/bin/time -v -o "$OUTPUT_ROOT/time.txt" \
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=1 \
  "$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py" \
  --train "$DATA_ROOT/train_clean.parquet" \
  --validation "$DATA_ROOT/validation.parquet" \
  --data-manifest "$DATA_ROOT/manifest.json" \
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb" \
  --esm-cache "$ESM_CACHE" \
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb" \
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json" \
  --output "$OUTPUT_ROOT/train" \
  --seed "$SEED" \
  --epochs "$EPOCHS" --min-epochs "$EPOCHS" --patience "$EPOCHS" \
  --batch-size "$BATCH_SIZE" --eval-batch-size 4096 --workers 16 \
  --lr 3e-4 --weight-decay 1e-4 --dropout 0.1 \
  --protein-mode pooled --shell-hops 2 --interaction-layers 3 \
  --fragment-cross-layers 1 --protein-latents 16 --lambda-cls 0 \
  --regression-kd-weight "$REGRESSION_KD_WEIGHT" --classification-kd-weight 0.5 \
  --sampling-mode uniform --class-weighting none --evidence-weighting \
  --sigma-floor 0.05 --initial-sigma 0.40 \
  --detach-scale-features --decoupled-mean-scale-loss \
  --kd-residual-adapter-dim "$KD_RESIDUAL_ADAPTER_DIM" \
  --mean-mse-weight "$MEAN_MSE_WEIGHT" \
  --kd-huber-delta "$KD_HUBER_DELTA" \
  --kd-mean-mse-weight "$KD_MEAN_MSE_WEIGHT" \
  "${smoke[@]}" \
  > "$OUTPUT_ROOT/console.out" 2> "$OUTPUT_ROOT/console.err"

printf '%s\n' "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUTPUT_ROOT/COMPLETE"
