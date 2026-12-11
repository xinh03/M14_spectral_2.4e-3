#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/home/caoduanhua/projects/bioisostere"
DATA_DIR="$PROJECT_ROOT/data/processed/application/m11/full_clean_iid"
CACHE_DIR="$PROJECT_ROOT/data/processed/application/m11/features"
RUN_DIR="$PROJECT_ROOT/results/application/modeling/m11_full_background"
TRAIN_DIR="$RUN_DIR/train"
AUTOTUNE_DIR="$RUN_DIR/batch_autotune"
PIPELINE_LOG="$RUN_DIR/pipeline.log"
PYTHON_BIN="$PROJECT_ROOT/.venv-model/bin/python"

cd "$PROJECT_ROOT"
mkdir -p "$DATA_DIR" "$CACHE_DIR" "$TRAIN_DIR" "$AUTOTUNE_DIR"
exec > >(tee -a "$PIPELINE_LOG") 2>&1

stage() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

on_error() {
  status=$?
  stage "流水线失败，exit_code=$status，line=$1"
  printf '%s\n' "failed exit_code=$status line=$1 utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RUN_DIR/FAILED"
  exit "$status"
}
trap 'on_error $LINENO' ERR

gpu_idle() {
  local requested="$1"
  local line index used util
  while IFS= read -r line; do
    IFS=',' read -r index used util <<< "$line"
    index="${index// /}"
    used="${used// /}"
    util="${util// /}"
    if [[ ",$requested," == *",$index,"* ]] && (( used > 5000 || util > 10 )); then
      return 1
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
  return 0
}

wait_for_gpus() {
  local requested="$1"
  until gpu_idle "$requested"; do
    stage "等待物理 GPU $requested 空闲（阈值：显存占用≤5GB且利用率≤10%）"
    nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
    sleep 60
  done
  stage "物理 GPU $requested 已空闲"
}

stage "M11 全量后台流水线启动"
stage "阶段1/7：从完整 evidence universe 构建清洗后的 train/validation/test"
if [[ ! -s "$DATA_DIR/manifest.json" ]]; then
  "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/build_m11_full_clean_split.py" \
    --source "$PROJECT_ROOT/data/processed/application/m7/quality_dataset/evidence_units.parquet" \
    --training-anchor "$PROJECT_ROOT/data/processed/application/m7/support_sets/S300k.parquet" \
    --warm-start-source-train "$PROJECT_ROOT/data/processed/application/m10/cleaning_v1/iid_train_clean.parquet" \
    --output "$DATA_DIR" --seed 20260802 --validation-ratio 0.10 --test-ratio 0.10 \
    | tee "$RUN_DIR/split_build.log"
else
  stage "检测到现有 manifest，跳过数据重建"
fi

stage "阶段2/7：构建完整 fragment topology cache"
if [[ ! -s "$CACHE_DIR/topology_fragment.manifest.json" ]]; then
  "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/cache_m8_fragment_topology.py" \
    --inputs "$DATA_DIR/train_clean.parquet" "$DATA_DIR/validation.parquet" "$DATA_DIR/test.parquet" \
    --input-manifest "$DATA_DIR/manifest.json" \
    --output "$CACHE_DIR/topology_fragment.lmdb" --batch-size 2048 --workers 32 \
    | tee "$RUN_DIR/topology_cache.log"
else
  stage "检测到现有 topology manifest，跳过 topology 重建"
fi

stage "阶段3/7：等待 GPU 6 后构建完整 GraphMVP atom-token cache"
wait_for_gpus "6"
if [[ ! -s "$CACHE_DIR/graphmvp_tokens.manifest.json" ]]; then
  CUDA_VISIBLE_DEVICES=6 "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/cache_m7_graphmvp_tokens.py" \
    --inputs "$DATA_DIR/train_clean.parquet" "$DATA_DIR/validation.parquet" "$DATA_DIR/test.parquet" \
    --checkpoint "$PROJECT_ROOT/third_party/checkpoints/graphmvp/pretraining_model.pth" \
    --output "$CACHE_DIR/graphmvp_tokens.lmdb" --batch-size 1024 --workers 32 \
    | tee "$RUN_DIR/graphmvp_cache.log"
else
  stage "检测到现有 GraphMVP manifest，跳过 GraphMVP 重建"
fi

stage "阶段4/7：逐分区审计模型输入缓存"
for partition in train_clean validation test; do
  "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/audit_m10_model_inputs.py" \
    --train "$DATA_DIR/$partition.parquet" \
    --graph-cache "$CACHE_DIR/graphmvp_tokens.lmdb" \
    --graph-manifest "$CACHE_DIR/graphmvp_tokens.manifest.json" \
    --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
    --topology-manifest "$CACHE_DIR/topology_fragment.manifest.json" \
    --output "$RUN_DIR/model_input_audit_$partition.json" \
    | tee "$RUN_DIR/model_input_audit_$partition.log"
done

stage "阶段5/7：等待 GPU 6,7，自动寻找最大安全 per-GPU batch"
wait_for_gpus "6,7"
chosen_batch=""
for candidate in 4096 3072 2560 2048 1536 1024 768 512; do
  candidate_dir="$AUTOTUNE_DIR/batch_$candidate"
  mkdir -p "$candidate_dir"
  stage "显存压力测试：per-GPU batch=$candidate"
  set +e
  CUDA_VISIBLE_DEVICES=6,7 "$PYTHON_BIN" -m torch.distributed.run \
    --standalone --nproc-per-node=2 "$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py" \
    --train "$DATA_DIR/train_clean.parquet" --validation "$DATA_DIR/validation.parquet" \
    --data-manifest "$DATA_DIR/manifest.json" \
    --graph-cache "$CACHE_DIR/graphmvp_tokens.lmdb" \
    --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
    --topology-cache "$CACHE_DIR/topology_fragment.lmdb" \
    --topology-manifest "$CACHE_DIR/topology_fragment.manifest.json" \
    --output "$candidate_dir" --seed 20260802 --epochs 1 --min-epochs 1 --patience 1 \
    --batch-size "$candidate" --eval-batch-size "$candidate" --workers 12 \
    --lr 3e-4 --pretrained-lr-scale 0.3333333333 --weight-decay 1e-4 --dropout 0.1 \
    --model-version m9 --protein-mode pooled --shell-hops 0 --interaction-layers 3 \
    --fragment-cross-layers 1 --protein-latents 16 --lambda-cls 0.2 \
    --init-checkpoint "$PROJECT_ROOT/results/application/modeling/m10_cleaning/clean_evidence_weighted_8epoch_seed20260802/best.pt" \
    --sampling-mode uniform --class-weighting inverse --evidence-weighting --smoke-rows 32768 \
    2>&1 | tee "$candidate_dir/console.log"
  candidate_status=${PIPESTATUS[0]}
  set -e
  if (( candidate_status == 0 )); then
    chosen_batch="$candidate"
    stage "显存压力测试通过：per-GPU batch=$chosen_batch"
    break
  fi
  stage "per-GPU batch=$candidate 失败，尝试更小 batch"
done
if [[ -z "$chosen_batch" ]]; then
  stage "所有 batch 候选均失败"
  exit 31
fi
printf '%s\n' "$chosen_batch" > "$RUN_DIR/chosen_batch_size.txt"

stage "阶段6/7：双 H200 正式训练，最大600轮、最少10轮、30轮无R²有效提升早停"
CUDA_VISIBLE_DEVICES=6,7 "$PYTHON_BIN" -m torch.distributed.run \
  --standalone --nproc-per-node=2 "$PROJECT_ROOT/scripts/application/train_m8_bidirectional_fragment.py" \
  --train "$DATA_DIR/train_clean.parquet" --validation "$DATA_DIR/validation.parquet" \
  --data-manifest "$DATA_DIR/manifest.json" \
  --graph-cache "$CACHE_DIR/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$CACHE_DIR/topology_fragment.lmdb" \
  --topology-manifest "$CACHE_DIR/topology_fragment.manifest.json" \
  --output "$TRAIN_DIR" --seed 20260802 --epochs 600 --min-epochs 10 --patience 30 \
  --batch-size "$chosen_batch" --eval-batch-size "$chosen_batch" --workers 16 \
  --lr 3e-4 --pretrained-lr-scale 0.3333333333 --weight-decay 1e-4 --dropout 0.1 \
  --model-version m9 --protein-mode pooled --shell-hops 0 --interaction-layers 3 \
  --fragment-cross-layers 1 --protein-latents 16 --lambda-cls 0.2 \
  --init-checkpoint "$PROJECT_ROOT/results/application/modeling/m10_cleaning/clean_evidence_weighted_8epoch_seed20260802/best.pt" \
  --sampling-mode uniform --class-weighting inverse --evidence-weighting \
  | tee "$RUN_DIR/training_console.log"

stage "阶段7/7：冻结 best.pt，用 validation 做温度校准，并一次性评价完整 test"
CUDA_VISIBLE_DEVICES=6 "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/evaluate_m8_four_class.py" \
  --checkpoint "$TRAIN_DIR/best.pt" \
  --train "$DATA_DIR/train_clean.parquet" \
  --calibration "$DATA_DIR/validation.parquet" \
  --validation "$DATA_DIR/test.parquet" \
  --graph-cache "$CACHE_DIR/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$CACHE_DIR/topology_fragment.lmdb" \
  --topology-manifest "$CACHE_DIR/topology_fragment.manifest.json" \
  --output "$RUN_DIR/final_test" --batch-size "$chosen_batch" --workers 16 \
  | tee "$RUN_DIR/final_test_console.log"

"$PYTHON_BIN" -m json.tool "$RUN_DIR/final_test/evaluation.json" \
  | tee -a "$RUN_DIR/final_test_console.log"
printf '%s\n' "completed utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RUN_DIR/COMPLETE"
stage "M11 全量后台流水线完成"
