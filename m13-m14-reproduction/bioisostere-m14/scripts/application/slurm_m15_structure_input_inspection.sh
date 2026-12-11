#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-struct-in
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-structure-input-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-structure-input-%j.err

set -Eeuo pipefail
PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/inspect_m15_structure_mapping_inputs.py" \
  --targets "$PROJECT_ROOT/data/processed/application/modeling/target_sequences.parquet" \
  --validation "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/validation.parquet"
