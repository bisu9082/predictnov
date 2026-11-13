# predictnov

Reproduction package for the manuscript
**"Out-of-Family Transfer of Molecular Representations for Authentic Chemical Fingerprints"**
(*Chemometrics and Intelligent Laboratory Systems*, manuscript CHEMOLAB-D-26-01165, revision 1).

We benchmark five molecular representations — RDKit physicochemical descriptors, DFT
quantum descriptors, ECFP fingerprints, and **frozen** ChemBERTa and MolFormer embeddings —
for out-of-family prediction of an authentic 58-channel colorimetric (ΔE) response, using the
four Novichok A-series agents as an experimentally measured, held-out chemical family. The
study is a single-platform chemometric stress test: for the joint 58-channel forecast no
representation reliably beats a concentration-matched baseline out of family (a dye-wise
formulation gains only a small, concentrated margin), the frozen embeddings do not transfer,
and standard pre-measurement diagnostics (GP posterior variance, nearest-neighbour distance,
Williams leverage, Hotelling T², DModX, split-conformal intervals) are incomplete or
non-actionable for this shift.

## Reproduce the reported results (no restricted data needed)
```bash
pip install -r requirements.txt
python code/reproduce.py       # prints the headline numbers from data/derived/
python code/diagnostics.py     # regenerates the applicability-domain / conformal tables
```

## Full pipeline (needs the access-controlled raw matrix; see data/README_DATA.md)
```bash
# place integrated_17compounds.csv (and, to recompute features, structures.json; see
# data/README_DATA.md) at data/processed/ , then run from the repository root:
python code/setup_feats.py          # RDKit/ECFP/ChemBERTa features -> data/derived/feats.npz
python code/molformer.py            # adds the MolFormer embedding
python code/analysis_main.py
python code/harden.py
python code/phase1_revision.py
python code/add_calc.py            # PLS and GP calibration (regenerates figures/Fig5)
python code/make_figs.py           # exploratory plots (figures/exploratory/) and results_table.tex
# Revision 1 analyses (SI Note S11, Tables S16-S18):
python code/revision_calc.py         # dye-wise forecast + authentic-fingerprint classifier reference
python code/ecfp_pc_sensitivity.py   # number-of-components sensitivity (ECFP, ChemBERTa, MolFormer)
```
Outputs of the revision analyses are archived in `data/derived/` (`reviewer_dyewise_agent.*`,
`reviewer_authentic_clf_pca10.json`, `ecfp_pc_sensitivity.json`).

## Layout
```
code/          analysis + robustness + diagnostics + figure scripts, reproduce.py
data/derived/  DFT descriptors, embeddings, predicted fingerprints, per-sample/per-seed
               metrics, baseline/robustness tables, applicability-domain & conformal outputs
data/README_DATA.md   how to obtain the access-controlled raw ΔE matrix
figures/       manuscript figures (revision 1). File names keep the original numbering; in the
               revised manuscript Figure 1 = Fig1_heatmap, 2 = Fig6_sizecurve,
               3 = Fig3_transfer_uncertainty, 4 = Fig5_calibration, 5 = Fig2_chemspace,
               6 = Fig4_identity
```

## Data availability and compliance
Molecular structures are identified by public **PubChem CIDs** (Supporting Information, Table S1),
so all analyte inputs are reproducible from open resources. The only component not redistributed
is the 58-channel authentic ΔE measurement matrix for the agents, which is governed by the
originating facility's release conditions (Chemical Weapons Convention compliance); it can be
provided to the editors and assigned reviewers under controlled access on request. This
repository contains no synthetic route or operational information.
