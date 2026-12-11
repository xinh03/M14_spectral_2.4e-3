#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-pockpair
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-pocket-paired-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-pocket-paired-%j.err

set -Eeuo pipefail
PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
RESULT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/compare_m14_validation_predictions.py" \
  --checkpoint-a "$RESULT_ROOT/m15-demob-pooled-inner-seq-h200-b4096-30epoch-seed20260803-v1/train/best_regression.pt" \
  --checkpoint-b "$RESULT_ROOT/m15-pocket-lite-inner-seq-h200-b4096-30epoch-seed20260803-v1/train/best_regression.pt" \
  --name-a m15_pooled_best_regression \
  --name-b m15_pocket_lite_best_regression \
  --allow-protein-mode-difference \
  --manifest "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/manifest.json" \
  --graph-cache "$PROJECT_ROOT/data/processed/application/m11/features/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$PROJECT_ROOT/data/processed/application/m11/features/topology_fragment.lmdb" \
  --protein-residue-cache "$PROJECT_ROOT/data/processed/application/m15/residue_cache_v1/esm2_residue_tokens.lmdb" \
  --protein-pocket-map "$PROJECT_ROOT/data/processed/application/m15/pocket_residue_mapping_v1/pocket_residues.parquet" \
  --output "$RESULT_ROOT/m15-pooled-pocket-paired-validation-v1" \
  --batch-size 2048 \
  --workers 8 \
  --bootstrap-resamples 1000
