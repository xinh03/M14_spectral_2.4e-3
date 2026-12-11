#!/usr/bin/env bash
# M14-hop+LigUnity + Contact-MDN + MetaPLI-style Context-ANP.
# From scratch on M12; seeds 42/1234/4321; batch ladder fills VRAM.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LOGS="$ROOT/experiments/contact_mdn/logs"
RUNS="$ROOT/repro-m14/train"
COLD="$ROOT/m13-m14-reproduction/data/processed/application/m12/iid_dev_multiscenario_test/test_scenarios/sequence_cluster_cold.parquet"
CONTACT_TRAIN=/tmp/m14_contact_cache/train
CONTACT_COLD=/tmp/m14_contact_cache/cold
CONTEXT_TRAIN="$ROOT/experiments/contact_mdn/context_bank/train"
CONTEXT_COLD="$ROOT/experiments/contact_mdn/context_bank/cold"
HOP_TRAIN="$ROOT/coldstart-m12/features/transmmp_v5/m12/train"
HOP_VALID="$ROOT/coldstart-m12/features/transmmp_v5/m12/validation"
HOP_TEST="$ROOT/coldstart-m12/features/transmmp_v5/m12/test"
LIG_TRAIN="$ROOT/experiments/ligunity/features/m12/train"
LIG_VALID="$ROOT/experiments/ligunity/features/m12/validation"
LIG_TEST="$ROOT/experiments/ligunity/features/m12/test"
SEEDS="${SEEDS:-42 1234 4321}"
BATCHES="${BATCHES:-6144 4096 3072 2048}"
mkdir -p "$LOGS"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
log() { echo "[contactctx] $(date -u +%FT%TZ) $*" | tee -a "$LOGS/queue_contact_context.log"; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
wait_gpu() {
  while true; do
    free=$(gpu_free_mb)
    if [ -n "$free" ] && [ "$free" -ge 70000 ]; then log "GPU ready: free=${free}MiB"; return 0; fi
    log "waiting GPU: free=${free:-?}MiB need=70000MiB"; sleep 60
  done
}
for seed in $SEEDS; do
  done_seed=""
  for bs in $BATCHES; do
    out="$RUNS/m14-b5-hybrid-hopmorgan-ligunity-contactmdn-contextanp-seed${seed}-e80-b${bs}"
    if [ -e "$out/COMPLETE" ]; then log "seed $seed b$bs already complete"; done_seed="$bs"; break; fi
    wait_gpu
    log "seed $seed train b$bs -> $out"
    env ROOT="$ROOT" USE_HOP_MORGAN=1 USE_LIGUNITY=1 USE_CONTACT_MDN=1 USE_CONTEXT_ANP=1 \
        CONTACT_CACHE="$CONTACT_TRAIN" CONTACT_AUX_WEIGHT=0.05 \
        CONTEXT_CACHE="$CONTEXT_TRAIN" CONTEXT_ANP_HIDDEN=128 CONTEXT_TOPK=16 \
        HOP_MORGAN_TRAIN_DIR="$HOP_TRAIN" HOP_MORGAN_VALIDATION_DIR="$HOP_VALID" \
        LIGUNITY_TRAIN_DIR="$LIG_TRAIN" LIGUNITY_VALIDATION_DIR="$LIG_VALID" \
        BATCH_SIZE="$bs" EVAL_BATCH_SIZE=2048 EPOCHS=80 MIN_EPOCHS=80 PATIENCE=80 \
        WORKERS=6 OUTPUT_ROOT="$out" \
        bash "$ROOT/scripts/coldstart/run_ot_m14.sh" hybrid "$seed" \
        >> "$LOGS/train_ctx_seed${seed}_b${bs}.log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && [ -e "$out/COMPLETE" ]; then done_seed="$bs"; log "seed $seed b$bs complete"; break; fi
    log "seed $seed b$bs failed rc=$rc; next batch"; rm -rf "$out"
  done
  [ -n "$done_seed" ] || { log "ABORT seed $seed"; exit 1; }
  out="$RUNS/m14-b5-hybrid-hopmorgan-ligunity-contactmdn-contextanp-seed${seed}-e80-b${done_seed}"
  if [ ! -e "$out/eval_test/metrics.json" ]; then
    log "seed $seed cold eval"
    /root/venv-model/bin/python -u "$ROOT/scripts/coldstart/evaluate_ot_m14.py" \
      --checkpoint "$out/train/best.pt" --parquet "$COLD" --output "$out/eval_test" \
      --batch-size 512 --device cuda --hop-morgan-dir "$HOP_TEST" --ligunity-dir "$LIG_TEST" \
      --contact-cache "$CONTACT_COLD" --context-cache "$CONTEXT_COLD" --protein-mode pooled \
      >> "$LOGS/eval_ctx_seed${seed}.log" 2>&1 || log "cold eval failed seed $seed"
  fi
  if [ -e "$out/eval_test/predictions.parquet" ]; then
    /root/venv-genscore/bin/python -u -m baselines.models.structure.ligunity.m12.make_eval_subsets \
      --predictions "$out/eval_test/predictions.parquet" --out-dir "$out/eval_test" \
      >> "$LOGS/eval_ctx_seed${seed}.log" 2>&1 || true
    for sub in full116 cold73 strict; do
      case "$sub" in
        full116) pred="$out/eval_test/predictions.parquet" ;;
        cold73) pred="$out/eval_test/cold_test_predictions_cold73.parquet" ;;
        strict) pred="$out/eval_test/cold_test_predictions_strict.parquet" ;;
      esac
      /root/venv-genscore/bin/python -u -m baselines.common.run_full_eval \
        --predictions "$pred" --model "m14_contact_context_seed${seed}" --split cold_test \
        --out-dir "$out/eval_test/$sub" --track M14_contact_context \
        --contamination M12_from_scratch >> "$LOGS/eval_ctx_seed${seed}_${sub}.log" 2>&1 || true
    done
  fi
done
log "all contact+context seeds done"
