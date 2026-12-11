#!/usr/bin/env bash
# Cold evaluation for the optimizer-study runs (the first queue used a stale
# interpreter path for this step).  Sequential on GPU0; skips finished dirs.
set -uo pipefail

ROOT=/remote-home/caoduanhua/shaoxin/project/mmp-ranking/bioisostere
PY=$ROOT/.venv-model/bin/python
LOGS=$ROOT/experiments/contact_mdn/logs/opt_study_20261207
COLD=$ROOT/m13-m14-reproduction/data/processed/application/m12/iid_dev_multiscenario_test/test_scenarios/sequence_cluster_cold.parquet
CONTACT_COLD=/tmp/m14_contact_cache/cold
HOP_TEST=$ROOT/coldstart-m12/features/transmmp_v5/m12/test
LIG_TEST=$ROOT/experiments/ligunity/features/m12/test
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOGS/eval_queue.log"; }

optimizers=(muon block_adam_spectral block_adam_rms)
for task in hybrid baseline; do
  for optimizer in "${optimizers[@]}"; do
    for seed in 42 1234; do
      if [[ "$task" == "hybrid" ]]; then
        suffix="-${optimizer}-hopmorgan-ligunity-contactmdn"
        extra=(--hop-morgan-dir "$HOP_TEST" --ligunity-dir "$LIG_TEST" --contact-cache "$CONTACT_COLD")
      else
        suffix="-${optimizer}"
        extra=()
      fi
      out=""
      for bs in 4096 3072 2048; do
        candidate="$ROOT/repro-m14/train/m14-b5-${task}-seed${seed}-e80${suffix}-b${bs}"
        [[ -e "$candidate/COMPLETE" ]] && { out="$candidate"; break; }
      done
      if [[ -z "$out" ]]; then log "$task $optimizer seed$seed: no COMPLETE run"; continue; fi
      if [[ -e "$out/eval_test/full116/cold_test_full_metrics.json" ]]; then log "$task $optimizer seed$seed: eval done"; continue; fi
      log "$task $optimizer seed$seed: eval $(basename "$out")"
      "$PY" -u "$ROOT/scripts/coldstart/evaluate_ot_m14.py" \
        --checkpoint "$out/train/best.pt" --parquet "$COLD" \
        --output "$out/eval_test" --batch-size 512 --device cuda \
        "${extra[@]}" --protein-mode pooled \
        >> "$LOGS/eval_${task}_${optimizer}_seed${seed}.log" 2>&1 \
        || { log "$task $optimizer seed$seed: evaluate failed"; continue; }
      /root/venv-genscore/bin/python -u -m baselines.models.structure.ligunity.m12.make_eval_subsets \
        --predictions "$out/eval_test/predictions.parquet" --out-dir "$out/eval_test" \
        >> "$LOGS/eval_${task}_${optimizer}_seed${seed}.log" 2>&1 || true
      for sub in full116 cold73 strict; do
        case "$sub" in
          full116) pred="$out/eval_test/predictions.parquet" ;;
          cold73)  pred="$out/eval_test/cold_test_predictions_cold73.parquet" ;;
          strict)  pred="$out/eval_test/cold_test_predictions_strict.parquet" ;;
        esac
        [[ -e "$pred" ]] || { log "$task $optimizer seed$seed: missing $sub predictions"; continue; }
        "$PY" -u -m baselines.common.run_full_eval \
          --predictions "$pred" --model "m14_${task}_${optimizer}_seed${seed}" --split cold_test \
          --out-dir "$out/eval_test/$sub" --track M14_optimizer_study \
          --contamination M12_from_scratch >> "$LOGS/eval_${task}_${optimizer}_seed${seed}.log" 2>&1 \
          || log "$task $optimizer seed$seed: full_eval $sub failed"
      done
    done
  done
done
log "optimizer-study eval queue done"
