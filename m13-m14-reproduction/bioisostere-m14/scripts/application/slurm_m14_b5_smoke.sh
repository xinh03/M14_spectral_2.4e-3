#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m14-b5-smoke
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b5-smoke-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b5-smoke-%j.err

set -Eeuo pipefail

export PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
export OUTPUT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m14-b5-decoupled-smoke-1epoch-v1
export PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export EPOCHS=1
export SMOKE_ROWS=831480
export MEAN_MSE_WEIGHT=0.0

exec bash "$PROJECT_ROOT/scripts/application/run_m14_b5_decoupled.sh"
