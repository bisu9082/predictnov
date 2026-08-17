# Data

## `derived/` (included, public, non-operational)
Everything needed to **reproduce the reported results**:
- `dft_results.csv` — computed global DFT reactivity descriptors (SI Table S2)
- `feats.npz` — pretrained ECFP / ChemBERTa / MolFormer embeddings (from public structures)
- `pred_fingerprints.npz` — model-predicted (not measured) A-series fingerprints
- `raw_results.csv` — per-sample / per-seed metrics (rmse, cosine, predicted sums, GP uncertainty)
- `phase1_results.json`, `harden_results.json`, `experiment_summary.json`, `results_table.tex`

`python code/reproduce.py` regenerates every headline number from these files, with no restricted data.

## `processed/` (raw measurement matrix — restricted)
The 58-channel authentic ΔE measurement matrix `integrated_17compounds.csv`
(17 agents × 4 concentrations × 58 channels) is governed by the originating facility's
release conditions and is **not** redistributed here. To re-run the full pipeline
end-to-end, place that file at `data/processed/integrated_17compounds.csv` and run
`python code/phase1_revision.py` and `python code/harden.py`. The matrix can be provided
to editors and assigned reviewers under controlled access on request (contact the
corresponding author).

All molecular structures are identified by public PubChem CIDs (see manuscript SI Table S1),
so all analyte inputs are reproducible from open resources.
