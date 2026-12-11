#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-retrieval
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-retrieval-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-retrieval-%j.err

set -Eeuo pipefail
PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
export OMP_NUM_THREADS=16
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/evaluate_m15_similarity_retrieval.py" \
  --train "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/train_clean.parquet" \
  --validation "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/validation.parquet" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --pocket-map "$PROJECT_ROOT/data/processed/application/m15/pocket_residue_mapping_v1/pocket_residues.parquet" \
  --residue-cache "$PROJECT_ROOT/data/processed/application/m15/residue_cache_v1/esm2_residue_tokens.lmdb" \
  --output /scratch/az20/ext-haoranli/bioisostere-m14-dev/results/m15-similarity-retrieval-v1 \
  --protein-neighbors 16 \
  --chemical-neighbors 32
