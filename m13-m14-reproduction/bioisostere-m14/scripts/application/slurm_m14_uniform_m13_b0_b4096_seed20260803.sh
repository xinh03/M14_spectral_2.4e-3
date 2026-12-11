#!/usr/bin/env bash
#SBATCH --job-name=bioiso-u-b0-s03
#SBATCH --account=az20
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-uniform-b0-s03-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m14-uniform-b0-s03-%j.err

set -Eeuo pipefail

export PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
export OUTPUT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m14-uniform-m13-b0-l40s-b4096-80epoch-seed20260803-v1
export PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export MODEL_VERSION=m13_b0

exec bash "$PROJECT_ROOT/scripts/application/run_m14_uniform_baseline.sh"
