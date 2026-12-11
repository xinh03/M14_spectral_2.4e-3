#!/usr/bin/env bash
#SBATCH --job-name=bioiso-b5-s04
#SBATCH --account=az20
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b5-s04-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b5-s04-%j.err

set -Eeuo pipefail

export PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
export OUTPUT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m14-b5-decoupled-huber-l40s-b4096-80epoch-seed20260804-v1
export PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export EPOCHS=80 SMOKE_ROWS=0 MEAN_MSE_WEIGHT=0.0
export REGRESSION_KD_WEIGHT=0.35 BATCH_SIZE=4096 SEED=20260804

exec bash "$PROJECT_ROOT/scripts/application/run_m14_b5_decoupled.sh"
