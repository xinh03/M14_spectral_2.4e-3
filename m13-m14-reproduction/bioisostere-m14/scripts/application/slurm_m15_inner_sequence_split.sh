#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-split
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-inner-split-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-inner-split-%j.err

set -Eeuo pipefail

PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python

export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/build_m15_inner_sequence_split.py" \
  --input "$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test/train_clean.parquet" \
  --output "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2"
