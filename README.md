# M14-spectral: cold-start MMP Δ-activity prediction

Public code snapshot for the **M14-spectral 2.4e-3** model: an M14-B5
cold-start backbone with OT-hybrid cross-attention, hop/MORGAN and Uni-Mol
side adapters, a contact-MDN auxiliary branch, and the `block_adam_spectral`
optimizer.

This repository contains **source code and configuration only**. It does not
contain model weights, datasets, feature caches, ligand LMDBs, contact caches,
or benchmark parquet files.

## Model

```
M14-B5 backbone (M13ProbabilisticEndpointDelta)
  + OT_HYBRID cross-attention (Sinkhorn, cosine cost, eps=0.1, 20 iter)
  + hop/MORGAN side adapter
  + Uni-Mol 128-d protein/ligand side adapter
  + contactMDN auxiliary branch
  + block_adam_spectral optimizer
```

The M14 backbone is unchanged: atom graphs → GraphMVP 300→384; ESM-2
mean/max → 16 protein latents; three bidirectional interaction layers;
multi-scale fragment readout; endpoint-conditioned Gaussian head (μ, σ) and
five-class CDF probabilities.

All side adapters are zero-initialised, so the model starts as the exact M14
baseline and learns the increments.

### Uni-Mol branch

The branch consumes the 128-d L2-normalised protein and ligand embeddings
shipped with the LigUnity release (ESM2-35M protein encoder and Uni-Mol ligand
encoder):

```text
[p(128), l(128), p⊙l(128), cos(p,l)(1)]
  → LayerNorm → Linear 385→64 → SiLU → Dropout → Linear 64→384
```

The 64→384 projection is zero-initialised. It is a side residual, not a full
LigUnity model or a pocket-ranking ensemble. The code retains the historical
`ligunity_*` identifiers and `USE_LIGUNITY` flag for checkpoint/config
compatibility; the architecture branch is the Uni-Mol branch.

### contactMDN

An all-atom contact mixture-density branch over ligand atom ↔ pocket contacts
(top-8 contacts per ligand atom, 12 RBF centres, 5 Gaussian components), with
auxiliary atom/bond reconstruction and `contact_aux_weight=0.05`. The branch
gate is zero-initialised and the side bias is added to the A/B fragment
readout.

## Reported result

Optimizer study, M12 `sequence_cluster_cold`, 2 seeds (42/1234), full-116
evaluation:

| R² | MAE | Spearman | NDCG@3 | lift | AUROC |
|---:|---:|---:|---:|---:|---:|
| +0.0312 | 0.4997 | 0.3282 | 0.6458 | +0.0788 | 0.6370 |

These numbers are from the optimizer study; they are not a claim that every
seed beats every baseline. NDCG is anchor NDCG@3 with min_size=10; lift is
relative to chance 0.5698.

## Layout

```
m13-m14-reproduction/bioisostere-m14/
  src/bioisostere_pipeline/       # M14 model, data, optimizers
  scripts/application/            # training entrypoints
  configs/                        # JSON configs
src/bioisostere_pipeline/coldstart/ot/
                                  # shared Sinkhorn/OT blocks
scripts/coldstart/run_ot_m14.sh   # train + validation eval
scripts/coldstart/evaluate_ot_m14.py
experiments/contact_mdn/scripts/  # contact cache / context bank builders
run_config.txt                    # exact optimizer/seed/batch snapshot
docs/                             # optimizer study notes
```

## Environment

```bash
pip install -r m13-m14-reproduction/bioisostere-m14/requirements-model.txt
export PYTHONPATH=$PWD/m13-m14-reproduction/bioisostere-m14/src:$PWD/m13-m14-reproduction/bioisostere-m14/scripts/application
```

Data and frozen feature caches are not included. The runner expects the M12
processed split and GraphMVP/ESM-2/topology caches, configured at the top of
`scripts/coldstart/run_ot_m14.sh`.

## Train

```bash
BATCH_SIZE=4096 \
OPTIMIZER=block_adam_spectral \
LR=3e-4 \
USE_HOP_MORGAN=1 \
USE_LIGUNITY=1 \
USE_CONTACT_MDN=1 \
CONTACT_AUX_WEIGHT=0.05 \
CONTACT_CACHE=/path/to/contact_cache/train \
bash scripts/coldstart/run_ot_m14.sh hybrid 42
```

The default `optimizer_lr_scale=8` gives effective LR 2.4e-3; set
`OPTIMIZER_LR_SCALE` to override.

## Notes

- `M14-spectral 2.4e-3` is a recipe/optimizer variant of
  `M14-contactMDN`, not a separate backbone.
- The `M14` baseline is `mode=baseline`, `interaction_module=attention`, with
  no side adapters.
- The code was extracted from an internal research repository. No license is
  granted by default; contact the repository owner before redistribution.
