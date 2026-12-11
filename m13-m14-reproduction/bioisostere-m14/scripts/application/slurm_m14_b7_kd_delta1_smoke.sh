#!/usr/bin/env bash
#SBATCH --job-name=bioiso-b7-smoke
#SBATCH --account=az20
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b7-smoke-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-b7-smoke-%j.err
set -Eeuo pipefail
export PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
export OUTPUT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m14-b7-kd-huber-delta1-l40s-b4096-smoke-v1
export PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export EPOCHS=1 SMOKE_ROWS=831480 BATCH_SIZE=4096 SEED=20260803
export MEAN_MSE_WEIGHT=0.0 KD_MEAN_MSE_WEIGHT=0.0 KD_HUBER_DELTA=1.0
export REGRESSION_KD_WEIGHT=0.35 KD_RESIDUAL_ADAPTER_DIM=0
exec bash "$PROJECT_ROOT/scripts/application/run_m14_b5_decoupled.sh"
