#!/usr/bin/env bash
# Optimizer study on the M12 cold task.
#
# Tasks:
#   hybrid   = M14-hop+LigUnity+Contact-MDN (ot_hybrid)
#   baseline = plain M14-B5 (attention)
#
# Optimizers (implemented from arXiv:2609.08381 / arXiv:2605.27662 and the
# Muon reference pseudocode, see bioisostere_pipeline/optimizers.py):
#   muon                : momentum + Newton-Schulz polar on 2-D weights
#   block_adam_spectral : Adam update rescaled per row-block to unit spectral norm
#   block_adam_rms      : Adam update rescaled per row-block to unit RMS
#
# Usage: queue_optimizer_study.sh <gpu> <task:optimizer:seed> ...
# Runs are sequential per GPU; the batch ladder starts at 4096 (previous
# hybrid runs peak at 78.2 GiB reserved) and falls back on OOM.
set -uo pipefail

GPU="${1:?usage: queue_optimizer_study.sh <gpu> <task:optimizer:seed> ...}"
shift
ROOT=/remote-home/caoduanhua/shaoxin/project/mmp-ranking/bioisostere
PY=/root/venv-model/bin/python
LOGS=$ROOT/experiments/contact_mdn/logs/opt_study_20261207
RUNS=$ROOT/repro-m14/train
COLD=$ROOT/m13-m14-reproduction/data/processed/application/m12/iid_dev_multiscenario_test/test_scenarios/sequence_cluster_cold.parquet
CONTACT_TRAIN=/tmp/m14_contact_cache/train
CONTACT_COLD=/tmp/m14_contact_cache/cold
HOP_TRAIN=$ROOT/coldstart-m12/features/transmmp_v5/m12/train
HOP_VALID=$ROOT/coldstart-m12/features/transmmp_v5/m12/validation
HOP_TEST=$ROOT/coldstart-m12/features/transmmp_v5/m12/test
LIG_TRAIN=$ROOT/experiments/ligunity/features/m12/train
LIG_VALID=$ROOT/experiments/ligunity/features/m12/validation
LIG_TEST=$ROOT/experiments/ligunity/features/m12/test
BATCHES=(4096 3072 2048)
mkdir -p "$LOGS"
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { printf '%s [gpu%s] %s\n' "$(date -u +%FT%TZ)" "$GPU" "$*" | tee -a "$LOGS/queue_gpu${GPU}.log"; }

for job in "$@"; do
  IFS=: read -r task optimizer seed <<< "$job"
  case "$task" in
    hybrid)
      mode=hybrid
      suffix="-${optimizer}-hopmorgan-ligunity-contactmdn"
      extra_env=(USE_HOP_MORGAN=1 USE_LIGUNITY=1 USE_CONTACT_MDN=1
                 HOP_MORGAN_TRAIN_DIR="$HOP_TRAIN" HOP_MORGAN_VALIDATION_DIR="$HOP_VALID"
                 LIGUNITY_TRAIN_DIR="$LIG_TRAIN" LIGUNITY_VALIDATION_DIR="$LIG_VALID"
                 CONTACT_CACHE="$CONTACT_TRAIN" CONTACT_AUX_WEIGHT=0.05)
      ;;
    baseline)
      mode=baseline
      suffix="-${optimizer}"
      extra_env=()
      ;;
    *) log "unknown task $task"; continue ;;
  esac

  done_bs=""
  for bs in "${BATCHES[@]}"; do
    out="$RUNS/m14-b5-${mode}-seed${seed}-e80${suffix}-b${bs}"
    if [[ -e "$out/COMPLETE" ]]; then log "$job b$bs already complete"; done_bs=$bs; break; fi
    log "$job train b$bs -> $out"
    env ROOT="$ROOT" OPTIMIZER="$optimizer" "${extra_env[@]}" \
        BATCH_SIZE="$bs" EVAL_BATCH_SIZE=2048 EPOCHS=80 MIN_EPOCHS=80 PATIENCE=80 \
        WORKERS=3 OUTPUT_ROOT="$out" \
        bash "$ROOT/scripts/coldstart/run_ot_m14.sh" "$mode" "$seed" \
        >> "$LOGS/${task}_${optimizer}_seed${seed}_b${bs}.log" 2>&1
    rc=$?
    if [[ "$rc" -eq 0 && -e "$out/COMPLETE" ]]; then
      done_bs=$bs
      log "$job b$bs complete"
      break
    fi
    log "$job b$bs failed rc=$rc; next batch"
    rm -rf "$out"
  done
  [[ -z "$done_bs" ]] && { log "$job ABORT: all batch sizes failed"; continue; }

  out="$RUNS/m14-b5-${mode}-seed${seed}-e80${suffix}-b${done_bs}"
  if [[ -e "$out/eval_test/metrics.json" ]]; then log "$job cold eval exists"; continue; fi
  log "$job cold eval"
  eval_args=()
  if [[ "$task" == "hybrid" ]]; then
    eval_args=(--hop-morgan-dir "$HOP_TEST" --ligunity-dir "$LIG_TEST" --contact-cache "$CONTACT_COLD")
  fi
  "$PY" -u "$ROOT/scripts/coldstart/evaluate_ot_m14.py" \
    --checkpoint "$out/train/best.pt" --parquet "$COLD" \
    --output "$out/eval_test" --batch-size 512 --device cuda \
    "${eval_args[@]}" --protein-mode pooled \
    >> "$LOGS/eval_${task}_${optimizer}_seed${seed}.log" 2>&1 \
    || log "$job cold eval failed"

  if [[ -e "$out/eval_test/predictions.parquet" ]]; then
    /root/venv-genscore/bin/python -u -m baselines.models.structure.ligunity.m12.make_eval_subsets \
      --predictions "$out/eval_test/predictions.parquet" --out-dir "$out/eval_test" \
      >> "$LOGS/eval_${task}_${optimizer}_seed${seed}.log" 2>&1 || true
    for sub in full116 cold73 strict; do
      case "$sub" in
        full116) pred="$out/eval_test/predictions.parquet" ;;
        cold73)  pred="$out/eval_test/cold_test_predictions_cold73.parquet" ;;
        strict)  pred="$out/eval_test/cold_test_predictions_strict.parquet" ;;
      esac
      /root/venv-genscore/bin/python -u -m baselines.common.run_full_eval \
        --predictions "$pred" --model "m14_${task}_${optimizer}_seed${seed}" --split cold_test \
        --out-dir "$out/eval_test/$sub" --track M14_optimizer_study \
        --contamination M12_from_scratch >> "$LOGS/eval_${task}_${optimizer}_seed${seed}.log" 2>&1 || true
    done
  fi
done
log "gpu${GPU} queue done"
