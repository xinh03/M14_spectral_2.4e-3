#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-rescache
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-residue-cache-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-residue-cache-%j.err

set -Eeuo pipefail

PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
OUTPUT_ROOT="$PROJECT_ROOT/data/processed/application/m15/residue_cache_v1"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "output already exists: $OUTPUT_ROOT" >&2
  exit 40
fi
mkdir -p "$OUTPUT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"

exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/cache_m7_esm_residue_tokens.py" \
  --inputs \
    "$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test/train_clean.parquet" \
    "$PROJECT_ROOT/data/processed/application/m12/iid_dev_multiscenario_test/validation.parquet" \
  --model "$PROJECT_ROOT/models/pretrained/esm2_t12_35M_UR50D" \
  --output "$OUTPUT_ROOT/esm2_residue_tokens.lmdb" \
  --batch-windows 32
