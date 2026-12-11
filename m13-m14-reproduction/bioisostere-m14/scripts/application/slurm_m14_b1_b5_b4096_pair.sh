#!/usr/bin/env bash
#SBATCH --job-name=bioiso-b1-b5b4096-pair
#SBATCH --account=az20
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b1-b5b4096-pair-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b1-b5b4096-pair-%j.err

set -Eeuo pipefail

project=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
results=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results
data_root="$project/data/processed/application/m12/iid_dev_multiscenario_test"
feature_root="$project/data/processed/application/m11/features"
python_bin=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python

export PYTHONPATH="$project/src:$project/scripts/application"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

"$python_bin" "$project/scripts/application/compare_m14_validation_predictions.py" \
  --checkpoint-a "$results/m14-scale-ablation-80epoch-seed20260803-v1/b1_endpoint_constant/train/last.pt" \
  --checkpoint-b "$results/m14-b5-decoupled-huber-l40s-b4096-80epoch-seed20260803-v1/train/last.pt" \
  --name-a b1_endpoint_constant_b8192_epoch80 \
  --name-b b5_decoupled_huber_b4096_epoch80 \
  --allow-training-batch-size-difference \
  --manifest "$data_root/manifest.json" \
  --graph-cache "$feature_root/graphmvp_tokens.lmdb" \
  --esm-cache "$project/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$feature_root/topology_fragment.lmdb" \
  --output "$results/m14-b1-b5-b4096-paired-validation-v1" \
  --batch-size 4096 --workers 16 --bootstrap-resamples 1000
