#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-cold-audit
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-cold-audit-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-cold-audit-%j.err

set -Eeuo pipefail
PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/analyze_m15_inner_cold_split.py" \
  --split-root "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2" \
  --output /scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m15-inner-sequence-cold-audit-v1
