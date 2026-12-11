#!/usr/bin/env bash
#SBATCH --job-name=bioiso-m15-panel-eval
#SBATCH --account=az20
#SBATCH --partition=fit
#SBATCH --qos=fitq
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-target-panel-eval-%j.out
#SBATCH --error=/scratch/az20/ext-haoranli/bioisostere-data/logs/m15-target-panel-eval-%j.err

set -Eeuo pipefail
PROJECT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/project
RESULT_ROOT=/scratch/az20/ext-haoranli/bioisostere-m14-dev/results
PYTHON_BIN=/projects/az20/ext-haoranli/envs/bioisostere-model/bin/python
export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/scripts/application"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/application/evaluate_m15_manual_target_panel.py" \
  --validation "$PROJECT_ROOT/data/processed/application/m15/inner_sequence_cluster_v2/validation.parquet" \
  --panel-manifest "$RESULT_ROOT/m15-manual-target-panel-v3/panel_manifest.json" \
  --graph-cache "$PROJECT_ROOT/data/processed/application/m11/features/graphmvp_tokens.lmdb" \
  --esm-cache "$PROJECT_ROOT/data/processed/application/modeling/features/sequence_cluster_holdout/m6_local_edit/esm2_proteins.pt" \
  --topology-cache "$PROJECT_ROOT/data/processed/application/m11/features/topology_fragment.lmdb" \
  --protein-residue-cache "$PROJECT_ROOT/data/processed/application/m15/residue_cache_v1/esm2_residue_tokens.lmdb" \
  --protein-pocket-map "$PROJECT_ROOT/data/processed/application/m15/pocket_residue_mapping_v1/pocket_residues.parquet" \
  --name pooled \
  --checkpoint "$RESULT_ROOT/m15-demob-pooled-inner-seq-h200-b4096-30epoch-seed20260803-v1/train/best_regression.pt" \
  --name residue \
  --checkpoint "$RESULT_ROOT/m15-demob-residue-inner-seq-h200-b4096-30epoch-seed20260803-v1/train/best_regression.pt" \
  --name group_weight \
  --checkpoint "$RESULT_ROOT/m15-demoa-group-weight-inner-seq-h200-b4096-30epoch-seed20260803-v1/train/best_regression.pt" \
  --name pocket \
  --checkpoint "$RESULT_ROOT/m15-pocket-lite-inner-seq-h200-b4096-30epoch-seed20260803-v1/train/best_regression.pt" \
  --output "$RESULT_ROOT/m15-manual-target-panel-evaluation-v1" \
  --batch-size 1024 \
  --workers 8
