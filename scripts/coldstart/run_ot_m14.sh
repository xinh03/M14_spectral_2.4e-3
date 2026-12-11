#!/usr/bin/env bash
# Train one M14-B5 (E0, no pocket-phys) OT arm and evaluate on validation only.
#
# Usage:
#   bash scripts/coldstart/run_ot_m14.sh <baseline|hybrid|replace> <seed>
#
# Env: EPOCHS (80), BATCH_SIZE (4096), SMOKE_ROWS (0), OUTPUT_ROOT,
#      MIN_EPOCHS, PATIENCE, WORKERS, OT_EPSILON, OT_ITERATIONS.
# Test labels are deliberately NOT read here; see final_eval_ot.sh.
set -Eeuo pipefail

ROOT="${ROOT:-/root/project/mmp-ranking/bioisostere}"
SRC=$ROOT/m13-m14-reproduction/bioisostere-m14
DATA=$ROOT/m13-m14-reproduction/data/processed/application/m12/iid_dev_multiscenario_test
FEAT=$ROOT/m13-m14-reproduction/data/processed/application/m11/features
ESM=$ROOT/m13-m14-reproduction/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt
MANIFEST=$ROOT/repro-m14/manifests/m12_manifest_local.json
if [[ -z "${PY:-}" ]]; then
  if [[ -x /root/venv-model/bin/python ]]; then
    PY=/root/venv-model/bin/python
  else
    PY=$ROOT/.venv-model/bin/python
  fi
fi

MODE="${1:?usage: run_ot_m14.sh <baseline|hybrid|replace> <seed>}"
SEED="${2:-20260803}"
case "$MODE" in
  baseline) MODULE=attention ;;
  hybrid) MODULE=ot_hybrid ;;
  replace) MODULE=ot_replace ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac

EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4096}"
WORKERS="${WORKERS:-6}"
SMOKE_ROWS="${SMOKE_ROWS:-0}"
EVAL_LIMIT="${EVAL_LIMIT:-0}"
MIN_EPOCHS="${MIN_EPOCHS:-$EPOCHS}"
PATIENCE="${PATIENCE:-$EPOCHS}"
OT_EPSILON="${OT_EPSILON:-0.1}"
OT_ITERATIONS="${OT_ITERATIONS:-20}"
USE_HOP_MORGAN="${USE_HOP_MORGAN:-0}"
HOP_TRAIN_DIR="${HOP_MORGAN_TRAIN_DIR:-$ROOT/coldstart-m12/features/transmmp_v5/m12/train}"
HOP_VALID_DIR="${HOP_MORGAN_VALIDATION_DIR:-$ROOT/coldstart-m12/features/transmmp_v5/m12/validation}"
USE_LIGUNITY="${USE_LIGUNITY:-0}"
LIGUNITY_TRAIN_DIR="${LIGUNITY_TRAIN_DIR:-$ROOT/experiments/ligunity/features/m12/train}"
LIGUNITY_VALID_DIR="${LIGUNITY_VALIDATION_DIR:-$ROOT/experiments/ligunity/features/m12/validation}"
LIGUNITY_HIDDEN="${LIGUNITY_HIDDEN:-64}"
USE_CONTACT_MDN="${USE_CONTACT_MDN:-0}"
CONTACT_CACHE="${CONTACT_CACHE:-/tmp/m14_contact_cache/train}"
CONTACT_AUX_WEIGHT="${CONTACT_AUX_WEIGHT:-0.05}"
USE_CONTEXT_ANP="${USE_CONTEXT_ANP:-0}"
CONTEXT_CACHE="${CONTEXT_CACHE:-$ROOT/experiments/contact_mdn/context_bank/train}"
CONTEXT_ANP_HIDDEN="${CONTEXT_ANP_HIDDEN:-128}"
CONTEXT_TOPK="${CONTEXT_TOPK:-16}"
OPTIMIZER="${OPTIMIZER:-adamw}"
OPTIMIZER_LR_SCALE="${OPTIMIZER_LR_SCALE:-}"
LR="${LR:-3e-4}"
PROTEIN_MODE="${PROTEIN_MODE:-pooled}"
PSICHIC_REGION_CACHE="${PSICHIC_REGION_CACHE:-$ROOT/coldstart-m12/psichic/cache/main/regions}"
PSICHIC_PAIR_CACHE="${PSICHIC_PAIR_CACHE:-}"
SUFFIX=""
if [[ "$SMOKE_ROWS" -gt 0 ]]; then
  SUFFIX="-smoke${SMOKE_ROWS}"
fi
if [[ "$OPTIMIZER" != "adamw" ]]; then
  SUFFIX="${SUFFIX}-${OPTIMIZER}"
fi
if [[ "$USE_HOP_MORGAN" == "1" ]]; then
  SUFFIX="${SUFFIX}-hopmorgan"
fi
if [[ "$USE_LIGUNITY" == "1" ]]; then
  SUFFIX="${SUFFIX}-ligunity"
fi
if [[ "$USE_CONTACT_MDN" == "1" ]]; then
  SUFFIX="${SUFFIX}-contactmdn"
fi
if [[ "$USE_CONTEXT_ANP" == "1" ]]; then
  SUFFIX="${SUFFIX}-contextanp"
fi
if [[ "$PROTEIN_MODE" == "psichic_regions" ]]; then
  SUFFIX="${SUFFIX}-psichic"
fi
# Keep the batch size in the directory name when it differs from the frozen
# B5 b4096 recipe, so the two waves can never be mixed up.
if [[ "$BATCH_SIZE" != "4096" ]]; then
  SUFFIX="${SUFFIX}-b${BATCH_SIZE}"
fi
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/repro-m14/train/m14-b5-${MODE}-seed${SEED}-e${EPOCHS}${SUFFIX}}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$SRC/src:$SRC/scripts/application"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ -e "$OUTPUT_ROOT/COMPLETE" ]]; then
  echo "skip $OUTPUT_ROOT: COMPLETE exists"
  exit 0
fi
mkdir -p "$OUTPUT_ROOT/train"

nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader > "$OUTPUT_ROOT/gpu.txt"
sha256sum "$SRC/scripts/application/train_m13_probabilistic.py" \
          "$SRC/scripts/application/train_m8_bidirectional_fragment.py" \
          "$SRC/src/bioisostere_pipeline/optimizers.py" \
          "$SRC/src/bioisostere_pipeline/modeling/bidirectional_fragment_model.py" \
          "$SRC/src/bioisostere_pipeline/modeling/cross_attention_model.py" \
          "$SRC/src/bioisostere_pipeline/modeling/ot_cross_attention.py" \
          "$MANIFEST" > "$OUTPUT_ROOT/source_and_split_sha256.txt"

SMOKE_ARG=()
if [[ "$SMOKE_ROWS" -gt 0 ]]; then
  SMOKE_ARG=(--smoke-rows "$SMOKE_ROWS")
fi
OPT_ARG=(--optimizer "$OPTIMIZER")
if [[ -n "$OPTIMIZER_LR_SCALE" ]]; then
  OPT_ARG+=(--optimizer-lr-scale "$OPTIMIZER_LR_SCALE")
fi
HOP_ARGS=()
if [[ "$USE_HOP_MORGAN" == "1" ]]; then
  HOP_ARGS=(--use-hop-morgan
            --hop-morgan-train-dir "$HOP_TRAIN_DIR"
            --hop-morgan-validation-dir "$HOP_VALID_DIR")
fi
LIG_ARGS=()
if [[ "$USE_LIGUNITY" == "1" ]]; then
  LIG_ARGS=(--use-ligunity
            --ligunity-train-dir "$LIGUNITY_TRAIN_DIR"
            --ligunity-validation-dir "$LIGUNITY_VALID_DIR"
            --ligunity-hidden "$LIGUNITY_HIDDEN")
fi
CONTACT_ARGS=()
if [[ "$USE_CONTACT_MDN" == "1" ]]; then
  CONTACT_ARGS=(--use-contact-mdn --contact-cache "$CONTACT_CACHE" --contact-aux-weight "$CONTACT_AUX_WEIGHT")
fi
CONTEXT_ARGS=()
if [[ "$USE_CONTEXT_ANP" == "1" ]]; then
  CONTEXT_ARGS=(--use-context-anp --context-cache "$CONTEXT_CACHE" --context-anp-hidden "$CONTEXT_ANP_HIDDEN" --context-topk "$CONTEXT_TOPK")
fi
PROTEIN_ARGS=()
if [[ "$PROTEIN_MODE" == "psichic_regions" ]]; then
  PROTEIN_ARGS=(--psichic-region-cache "$PSICHIC_REGION_CACHE")
  if [[ -n "$PSICHIC_PAIR_CACHE" ]]; then
    PROTEIN_ARGS+=(--psichic-pair-cache "$PSICHIC_PAIR_CACHE" --psichic-side-adapter)
  fi
fi
RESUME_ARG=()
if [[ -e "$OUTPUT_ROOT/train/last.pt" ]]; then
  RESUME_ARG=(--resume-checkpoint "$OUTPUT_ROOT/train/last.pt")
fi

cd "$SRC"
echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUTPUT_ROOT/time.txt"
printf 'mode=%s module=%s seed=%s epochs=%s batch=%s smoke_rows=%s epsilon=%s iterations=%s protein=%s optimizer=%s lr=%s lr_scale=%s\n' \
  "$MODE" "$MODULE" "$SEED" "$EPOCHS" "$BATCH_SIZE" "$SMOKE_ROWS" "$OT_EPSILON" "$OT_ITERATIONS" "$PROTEIN_MODE" "$OPTIMIZER" "$LR" "${OPTIMIZER_LR_SCALE:-default}" \
  > "$OUTPUT_ROOT/run_config.txt"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29600 + SEED % 1000)) RANK=0 WORLD_SIZE=1 LOCAL_RANK=0

"$PY" "$SRC/scripts/application/train_m13_probabilistic.py" \
  --train "$DATA/train_clean.parquet" \
  --validation "$DATA/validation.parquet" \
  --data-manifest "$MANIFEST" \
  --graph-cache "$FEAT/graphmvp_tokens.lmdb" \
  --esm-cache "$ESM" \
  --topology-cache "$FEAT/topology_fragment.lmdb" \
  --topology-manifest "$FEAT/topology_fragment.manifest.json" \
  --output "$OUTPUT_ROOT/train" \
  --seed "$SEED" \
  --epochs "$EPOCHS" --min-epochs "$MIN_EPOCHS" --patience "$PATIENCE" \
  --batch-size "$BATCH_SIZE" --eval-batch-size "$EVAL_BATCH_SIZE" --workers "$WORKERS" \
  --lr "$LR" --weight-decay 1e-4 --dropout 0.1 \
  "${OPT_ARG[@]}" \
  --protein-mode "$PROTEIN_MODE" --shell-hops 2 --interaction-layers 3 \
  "${PROTEIN_ARGS[@]}" \
  --fragment-cross-layers 1 --protein-latents 16 --lambda-cls 0 \
  --regression-kd-weight 0.35 --classification-kd-weight 0.5 \
  --sampling-mode uniform --class-weighting none --evidence-weighting \
  --sigma-floor 0.05 --initial-sigma 0.40 \
  --detach-scale-features --decoupled-mean-scale-loss \
  --kd-residual-adapter-dim 0 --mean-mse-weight 0.0 \
  --kd-huber-delta 0.5 --kd-mean-mse-weight 0.0 \
  --interaction-module "$MODULE" \
  --ot-epsilon "$OT_EPSILON" --ot-iterations "$OT_ITERATIONS" \
  "${HOP_ARGS[@]}" "${LIG_ARGS[@]}" "${CONTACT_ARGS[@]}" "${CONTEXT_ARGS[@]}" \
  "${RESUME_ARG[@]}" "${SMOKE_ARG[@]}" \
  > "$OUTPUT_ROOT/console.out" 2> "$OUTPUT_ROOT/console.err"

LIMIT_ARG=()
if [[ "$EVAL_LIMIT" -gt 0 ]]; then
  LIMIT_ARG=(--limit "$EVAL_LIMIT")
fi
HOP_EVAL_ARGS=()
if [[ "$USE_HOP_MORGAN" == "1" ]]; then
  HOP_EVAL_ARGS=(--hop-morgan-dir "$HOP_VALID_DIR")
fi
LIG_EVAL_ARGS=()
if [[ "$USE_LIGUNITY" == "1" ]]; then
  LIG_EVAL_ARGS=(--ligunity-dir "$LIGUNITY_VALID_DIR")
fi
CONTACT_EVAL_ARGS=()
if [[ "$USE_CONTACT_MDN" == "1" ]]; then
  CONTACT_EVAL_ARGS=(--contact-cache "$CONTACT_CACHE")
fi
CONTEXT_EVAL_ARGS=()
if [[ "$USE_CONTEXT_ANP" == "1" ]]; then
  CONTEXT_EVAL_ARGS=(--context-cache "$CONTEXT_CACHE")
fi
PROTEIN_EVAL_ARGS=(--protein-mode "$PROTEIN_MODE")
if [[ "$PROTEIN_MODE" == "psichic_regions" ]]; then
  PROTEIN_EVAL_ARGS+=(--psichic-region-cache "$PSICHIC_REGION_CACHE")
  if [[ -n "$PSICHIC_PAIR_CACHE" ]]; then
    PROTEIN_EVAL_ARGS+=(--psichic-pair-cache "$PSICHIC_PAIR_CACHE")
  fi
fi
"$PY" "$ROOT/scripts/coldstart/evaluate_ot_m14.py" \
  --checkpoint "$OUTPUT_ROOT/train/best.pt" \
  --parquet "$DATA/validation.parquet" \
  --output "$OUTPUT_ROOT/eval_validation" \
  --batch-size 512 --device "${EVAL_DEVICE:-cuda}" \
  "${HOP_EVAL_ARGS[@]}" "${LIG_EVAL_ARGS[@]}" "${CONTACT_EVAL_ARGS[@]}" "${CONTEXT_EVAL_ARGS[@]}" "${PROTEIN_EVAL_ARGS[@]}" "${LIMIT_ARG[@]}" \
  > "$OUTPUT_ROOT/evaluate_validation.log" 2>&1

echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUTPUT_ROOT/time.txt"
printf '%s\n' "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUTPUT_ROOT/COMPLETE"
