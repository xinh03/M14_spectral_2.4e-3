#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?set PROJECT_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:?set PYTHON_BIN}"
MODEL_VERSION="${MODEL_VERSION:?set MODEL_VERSION to m12 or m13_b0}"

DATA_ROOT="$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
ESM_CACHE="$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"

if [[ "$MODEL_VERSION" != "m12" && "$MODEL_VERSION" != "m13_b0" ]]; then
  echo "MODEL_VERSION must be m12 or m13_b0: $MODEL_VERSION" >&2
  exit 41
fi
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "output already exists: $OUTPUT_ROOT" >&2
  exit 40
fi
mkdir -p "$OUTPUT_ROOT/train"

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader \
  > "$OUTPUT_ROOT/gpu.txt"
sha256sum \
  "$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py" \
  "$PROJECT_ROOT/scripts/application/train_m12_endpoint_aware.py" \
  "$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py" \
  "$PROJECT_ROOT/src/bioisostere_pipeline/modeling/endpoint_tasks.py" \
  "$PROJECT_ROOT/src/bioisostere_pipeline/modeling/bidirectional_fragment_model.py" \
  "$DATA_ROOT/manifest.json" \
  "$FEATURE_ROOT/graphmvp_tokens.manifest.json" \
  "$FEATURE_ROOT/topology_fragment.manifest.json" \
  "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.manifest.json" \
  > "$OUTPUT_ROOT/source_data_feature_sha256.txt"

common=(
  --train "$DATA_ROOT/train_clean.parquet"
  --validation "$DATA_ROOT/validation.parquet"
  --data-manifest "$DATA_ROOT/manifest.json"
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb"
  --esm-cache "$ESM_CACHE"
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb"
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json"
  --output "$OUTPUT_ROOT/train"
  --seed 20260803
  --epochs 80
  --min-epochs 80
  --patience 80
  --batch-size 4096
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
  --regression-kd-weight 0.35
  --classification-kd-weight 0.5
  --sampling-mode uniform
  --evidence-weighting
)

if [[ "$MODEL_VERSION" == "m12" ]]; then
  entrypoint="$PROJECT_ROOT/scripts/application/train_m12_endpoint_aware.py"
  model_args=(--lambda-cls 0.2 --class-weighting inverse)
else
  entrypoint="$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py"
  model_args=(
    --lambda-cls 0
    --class-weighting none
    --sigma-floor 0.05
    --initial-sigma 0.40
  )
fi

cd "$PROJECT_ROOT"
/usr/bin/time -v -o "$OUTPUT_ROOT/time.txt" \
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=1 \
  "$entrypoint" \
  "${common[@]}" \
  "${model_args[@]}" \
  > "$OUTPUT_ROOT/console.out" 2> "$OUTPUT_ROOT/console.err"

printf '%s\n' "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUTPUT_ROOT/COMPLETE"
