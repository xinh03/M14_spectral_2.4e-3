#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:?set PROJECT_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT}"
PYTHON_BIN="${PYTHON_BIN:?set PYTHON_BIN}"
PROTEIN_MODE="${PROTEIN_MODE:?set PROTEIN_MODE to pooled or residue}"
EPOCHS="${EPOCHS:-30}"
SMOKE_ROWS="${SMOKE_ROWS:-0}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
WORKERS="${WORKERS:-8}"
SEQUENCE_CLUSTER_WEIGHTING="${SEQUENCE_CLUSTER_WEIGHTING:-0}"

if [[ "$PROTEIN_MODE" != "pooled" && "$PROTEIN_MODE" != "residue" && "$PROTEIN_MODE" != "pocket" ]]; then
  echo "PROTEIN_MODE must be pooled, residue, or pocket: $PROTEIN_MODE" >&2
  exit 41
fi
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "output already exists: $OUTPUT_ROOT" >&2
  exit 40
fi

SPLIT_ROOT="$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2"
RESIDUE_ROOT="$PROJECT_ROOT/data/processed/application/m15/residue_cache_v1"
POCKET_ROOT="$PROJECT_ROOT/data/processed/application/m15/pocket_residue_mapping_v1"
FEATURE_ROOT="$PROJECT_ROOT/data/processed/application/m11/features"
ESM_CACHE="$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"
if [[ ! -f "$SPLIT_ROOT/manifest.json" ]]; then
  echo "missing inner split manifest: $SPLIT_ROOT/manifest.json" >&2
  exit 42
fi
if [[ "$PROTEIN_MODE" != "pooled" && ! -f "$RESIDUE_ROOT/esm2_residue_tokens.manifest.json" ]]; then
  echo "missing residue cache manifest" >&2
  exit 43
fi
if [[ "$PROTEIN_MODE" == "pocket" && ! -f "$POCKET_ROOT/manifest.json" ]]; then
  echo "missing pocket residue mapping manifest" >&2
  exit 44
fi
mkdir -p "$OUTPUT_ROOT/train"

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader \
  > "$OUTPUT_ROOT/gpu.txt"
hash_inputs=(
  "$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py"
  "$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py"
  "$PROJECT_ROOT/src/bioisostere_pipeline/modeling/endpoint_tasks.py"
  "$PROJECT_ROOT/src/bioisostere_pipeline/modeling/bidirectional_fragment_model.py"
  "$SPLIT_ROOT/manifest.json"
  "$FEATURE_ROOT/graphmvp_tokens.manifest.json"
  "$FEATURE_ROOT/topology_fragment.manifest.json"
  "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.manifest.json"
)
if [[ "$PROTEIN_MODE" != "pooled" ]]; then
  hash_inputs+=("$RESIDUE_ROOT/esm2_residue_tokens.manifest.json")
fi
if [[ "$PROTEIN_MODE" == "pocket" ]]; then
  hash_inputs+=("$POCKET_ROOT/manifest.json" "$POCKET_ROOT/pocket_residues.parquet")
fi
sha256sum "${hash_inputs[@]}" > "$OUTPUT_ROOT/source_data_feature_sha256.txt"

smoke=()
if [[ "$SMOKE_ROWS" -gt 0 ]]; then
  smoke=(--smoke-rows "$SMOKE_ROWS")
fi
group_weighting=()
if [[ "$SEQUENCE_CLUSTER_WEIGHTING" == "1" ]]; then
  group_weighting=(--sequence-cluster-weighting)
fi
pocket=()
if [[ "$PROTEIN_MODE" == "pocket" ]]; then
  pocket=(--protein-pocket-map "$POCKET_ROOT/pocket_residues.parquet")
fi

cd "$PROJECT_ROOT"
/usr/bin/time -v -o "$OUTPUT_ROOT/time.txt" \
  "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc-per-node=1 \
  "$PROJECT_ROOT/scripts/application/train_m13_probabilistic.py" \
  --train "$SPLIT_ROOT/train_clean.parquet" \
  --validation "$SPLIT_ROOT/validation.parquet" \
  --data-manifest "$SPLIT_ROOT/manifest.json" \
  --graph-cache "$FEATURE_ROOT/graphmvp_tokens.lmdb" \
  --esm-cache "$ESM_CACHE" \
  --topology-cache "$FEATURE_ROOT/topology_fragment.lmdb" \
  --topology-manifest "$FEATURE_ROOT/topology_fragment.manifest.json" \
  --protein-mode "$PROTEIN_MODE" \
  --protein-residue-cache "$RESIDUE_ROOT/esm2_residue_tokens.lmdb" \
  "${pocket[@]}" \
  --output "$OUTPUT_ROOT/train" \
  --seed 20260803 \
  --epochs "$EPOCHS" --min-epochs "$EPOCHS" --patience "$EPOCHS" \
  --batch-size "$BATCH_SIZE" --eval-batch-size "$BATCH_SIZE" --workers "$WORKERS" \
  --lr 3e-4 --weight-decay 1e-4 --dropout 0.1 \
  --shell-hops 2 --interaction-layers 3 --fragment-cross-layers 1 --protein-latents 16 \
  --lambda-cls 0 --regression-kd-weight 0.35 --classification-kd-weight 0.5 \
  --sampling-mode uniform --class-weighting none --evidence-weighting \
  "${group_weighting[@]}" \
  --sigma-floor 0.05 --initial-sigma 0.40 \
  --detach-scale-features --decoupled-mean-scale-loss \
  "${smoke[@]}" \
  > "$OUTPUT_ROOT/console.out" 2> "$OUTPUT_ROOT/console.err"

printf '%s\n' "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUTPUT_ROOT/COMPLETE"
