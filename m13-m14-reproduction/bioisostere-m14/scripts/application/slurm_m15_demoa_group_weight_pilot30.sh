#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-agrp30
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-demoa-group30-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-demoa-group30-%j.err

set -Eeuo pipefail
export PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
export OUTPUT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m15-demoa-group-weight-inner-seq-h200-b4096-30epoch-seed20260803-v1
export PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export PROTEIN_MODE=pooled
export EPOCHS=30
export SMOKE_ROWS=0
export BATCH_SIZE=4096
export WORKERS=8
export SEQUENCE_CLUSTER_WEIGHTING=1
exec bash "$PROJECT_ROOT/scripts/application/run_m15_demob_pilot.sh"
