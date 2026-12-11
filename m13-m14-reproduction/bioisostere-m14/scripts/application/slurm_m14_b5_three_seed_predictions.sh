#!/usr/bin/env bash
#SBATCH --job-name=bioiso-b5-3seed-pred
#SBATCH --account=az20
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b5-3seed-pred-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b5-3seed-pred-%j.err

set -Eeuo pipefail

project=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
results=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results
data_root="$project/data/processed/application/m12/iid_dev_multiscenario_test"
feature_root="$project/data/processed/application/m11/features"
python_bin=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
seed03="$results/m14-b5-decoupled-huber-l40s-b4096-80epoch-seed20260803-v1/train/last.pt"

export PYTHONPATH="$project/src:$project/scripts/application"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0

common=(
  --manifest "$data_root/manifest.json"
  --graph-cache "$feature_root/graphmvp_tokens.lmdb"
  --esm-cache "$project/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt"
  --topology-cache "$feature_root/topology_fragment.lmdb"
  --batch-size 4096 --workers 16 --bootstrap-resamples 100
  --allow-training-seed-difference
)

"$python_bin" "$project/scripts/application/compare_m14_validation_predictions.py" \
  --checkpoint-a "$seed03" \
  --checkpoint-b "$results/m14-b5-decoupled-huber-l40s-b4096-80epoch-seed20260804-v1/train/last.pt" \
  --name-a b5_seed20260803 --name-b b5_seed20260804 \
  --output "$results/m14-b5-seed03-seed04-predictions-v1" \
  "${common[@]}"

"$python_bin" "$project/scripts/application/compare_m14_validation_predictions.py" \
  --checkpoint-a "$seed03" \
  --checkpoint-b "$results/m14-b5-decoupled-huber-l40s-b4096-80epoch-seed20260805-v1/train/last.pt" \
  --name-a b5_seed20260803 --name-b b5_seed20260805 \
  --output "$results/m14-b5-seed03-seed05-predictions-v1" \
  "${common[@]}"
