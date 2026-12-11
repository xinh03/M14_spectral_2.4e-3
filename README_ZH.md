# M14 code bundle

This bundle contains **code and configuration only**; no model weights, no
parquet/lmdb caches, no data.

## Layout

- `m13-m14-reproduction/bioisostere-m14/src` — M14 package source.
- `m13-m14-reproduction/bioisostere-m14/scripts/application` — training entrypoints.
- `m13-m14-reproduction/bioisostere-m14/configs` — JSON configs.
- `src/bioisostere_pipeline/coldstart/ot` — shared Sinkhorn/OT blocks (loaded by `ot_cross_attention.py`).
- `scripts/coldstart/run_ot_m14.sh` — train + validation eval runner.
- `scripts/coldstart/evaluate_ot_m14.py` — cold/IID evaluator.
- `run_config.txt` — exact recipe/seed/batch snapshot.
- `README_ZH.md` — this file.

## Environment

Install `requirements-model.txt` (and `requirements-tabular.txt` if needed).
Data/features are **not** included; paths are controlled by `run_ot_m14.sh`
(`DATA`, `FEAT`, `ESM`, `MANIFEST`, etc.).
