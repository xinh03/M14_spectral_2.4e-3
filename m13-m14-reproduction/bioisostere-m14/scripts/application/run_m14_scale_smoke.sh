#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?set PROJECT_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:?set PYTHON_BIN}"

DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
ESM_CACHE="$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "output already exists: $OUTPUT_ROOT" >&2
  exit 40
fi
mkdir -p "$OUTPUT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

common=(
  --train "$DATA_ROOT/train_clean.parquet"
  --validation "$DATA_ROOT/validation.parquet"
  --data-manifest "$DATA_ROOT/manifest.json"
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb"
  --esm-cache "$ESM_CACHE"
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb"
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json"
  --seed 20260803
  --batch-size 8192
  --eval-batch-size 4096
  --workers 16
  --lr 3e-4
  --weight-decay 1e-4
  --dropout 0.1
  --protein-mode pooled
  --shell-hops 2
  --interaction-layers 3
  --fragment-cross-layers 1
  --protein-latents 16
  --lambda-cls 0
  --regression-kd-weight 0.35
  --classification-kd-weight 0.5
  --sampling-mode uniform
  --class-weighting none
  --evidence-weighting
  --sigma-floor 0.05
  --initial-sigma 0.40
  --smoke-rows 831480
)

run_variant() {
  local name="$1"
  local epochs="$2"
  shift 2
  local output="$OUTPUT_ROOT/$name"
  mkdir -p "$output"
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=1 \
    "$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py" \
    "${common[@]}" \
    --output "$output/train" \
    --epochs "$epochs" \
    --min-epochs "$epochs" \
    --patience "$epochs" \
    "$@" \
    > "$output/console.out" 2> "$output/console.err"
}

run_variant b1_endpoint_constant 1 --scale-mode endpoint_constant
run_variant b2_scale_lr_0p1 1 --scale-lr-scale 0.1
run_variant b3_scale_warmup 2 --scale-warmup-epochs 1

printf '%s\n' "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUTPUT_ROOT/COMPLETE"
