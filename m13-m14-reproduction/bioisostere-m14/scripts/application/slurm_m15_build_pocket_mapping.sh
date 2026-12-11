#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-pocketmap
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-pocket-map-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-pocket-map-%j.err

set -Eeuo pipefail
PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/build_m15_pocket_residue_mapping.py" \
  --targets "$PROJECT_ROOT/data/processed/application/modeling/target_sequences.parquet" \
  --train "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/train_clean.parquet" \
  --validation "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/validation.parquet" \
  --output "$PROJECT_ROOT/data/processed/application/m15/pocket_residue_mapping_v1" \
  --workers 8
