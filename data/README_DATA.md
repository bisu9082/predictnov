# Data

## data/derived/  (redistributed, CC BY 4.0)
Everything needed to reproduce the reported numbers **without** the restricted raw matrix:
computed DFT quantum descriptors, frozen ChemBERTa / MolFormer / ECFP features, model-predicted
fingerprints, per-sample and per-seed error metrics, baseline and regression-head robustness
tables, family-holdout results, the training-size / positive-control / permutation / preprocessing
outputs (`remedy_results.json`), the applicability-domain and split-conformal diagnostics
(`applicability_domain_diagnostics.csv`, `ad_uq_summary.csv`), and the revision-2 controls and
output-grouping analyses (`r2_*.json`, `r2_predictions.npz`, `r2_grouping_predictions.npz`).

**No measured ΔE value is redistributed in this directory.** The prediction archives carry model
outputs, predictive standard deviations, agent labels, concentrations and channel names only, and
deliberately carry no `measured` array; scripts that need measured values read them from the
access-controlled matrix under `data/processed/`.

`python code/reproduce.py` and `python code/diagnostics.py` run entirely from this directory.

## data/processed/  (NOT redistributed — access controlled)
The full end-to-end pipeline additionally requires two files that are not included here:

- `integrated_17compounds.csv` — the 58-channel authentic ΔE measurement matrix. It is governed by the
  originating facility's release conditions (Chemical Weapons Convention compliance) and can be provided
  to the editors and assigned reviewers under controlled access on request.
- `structures.json` — a mapping from agent tag to SMILES (`{"DMMP": "...", ...}`, the 17 tags of SI
  Table S1). Structures are deliberately not embedded in this repository; build the file from the
  public PubChem CIDs listed in SI Table S1. It is needed only to recompute the RDKit, ECFP and
  pretrained-embedding features (`code/setup_feats.py`, `code/molformer.py`, `code/analysis_main.py`);
  the computed features are already provided in `data/derived/feats.npz`.

The integrated matrix contains one fingerprint per agent and concentration, so replicate-level
statistics (per-channel %RSD, ΔE noise floor) cannot be derived from it (see SI Note S11).
