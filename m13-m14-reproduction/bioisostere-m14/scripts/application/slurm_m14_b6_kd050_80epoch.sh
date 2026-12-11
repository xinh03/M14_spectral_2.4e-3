#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m14-b6kd50
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b6kd50-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b6kd50-%j.err

set -Eeuo pipefail

export PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
export OUTPUT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m14-b6-decoupled-huber-kd050-80epoch-seed20260803-v1
export PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export EPOCHS=80
export SMOKE_ROWS=0
export MEAN_MSE_WEIGHT=0.0
export REGRESSION_KD_WEIGHT=0.50

exec bash "$PROJECT_ROOT/scripts/application/run_m14_b5_decoupled.sh"
