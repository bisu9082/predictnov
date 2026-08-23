# Data

## data/derived/  (redistributed, CC BY 4.0)
Everything needed to reproduce the reported numbers **without** the restricted raw matrix:
computed DFT quantum descriptors, frozen ChemBERTa / MolFormer / ECFP features, model-predicted
fingerprints, per-sample and per-seed error metrics, baseline and regression-head robustness
tables, family-holdout results, the training-size / positive-control / permutation / preprocessing
outputs (`remedy_results.json`), and the applicability-domain and split-conformal diagnostics
(`applicability_domain_diagnostics.csv`, `ad_uq_summary.csv`).

`python code/reproduce.py` and `python code/diagnostics.py` run entirely from this directory.

## data/processed/  (NOT redistributed — access controlled)
The full end-to-end pipeline additionally requires the 58-channel authentic ΔE measurement
matrix `integrated_17compounds.csv`. This matrix is governed by the originating facility's
release conditions (Chemical Weapons Convention compliance) and is **not** included here.
Place it at `data/processed/integrated_17compounds.csv` to enable `code/setup_feats.py` and the
full pipeline. Aggregate, non-restricted reproducibility summaries (per-channel %RSD and the
ΔE noise floor) and the matrix itself can be provided to the editors and assigned reviewers
under controlled access on request.
