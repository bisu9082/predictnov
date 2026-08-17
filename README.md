# predictnov

Reproduction package for the manuscript
**"Out-of-Family Transfer of Molecular Representations for Authentic Chemical Fingerprints"**
(*Journal of Chemical Information and Modeling*, ci-2026-02802k).

We benchmark five molecular representations — RDKit physicochemical descriptors, DFT
quantum descriptors, ECFP fingerprints, and frozen ChemBERTa and MolFormer embeddings —
for out-of-family prediction of an authentic 58-channel colorimetric (ΔE) response, using
four Novichok A-series agents as an experimentally measured held-out chemical family.

## Reproduce the reported results (no restricted data needed)
```bash
pip install -r requirements.txt        # numpy, pandas, scipy, scikit-learn
python code/reproduce.py               # prints/verifies every headline number from data/derived/
```

## Full pipeline (needs the access-controlled raw matrix; see data/README_DATA.md)
```bash
# place integrated_17compounds.csv at data/processed/ , then:
python code/phase1_revision.py         # baselines, 6-classifier identity test, agent-level stats
python code/harden.py                  # leave-one-family-out + frozen-embedding multi-head
python code/make_figs.py               # Figures 1-4
```

## Layout
- `code/` — analysis and figure scripts + `reproduce.py`
- `data/derived/` — non-operational derived data that reproduces the reported numbers
- `data/processed/` — location for the restricted raw ΔE matrix (not distributed)
- `figures/` — manuscript Figures 1–4

## Data availability
Code and derived data: public (this repository). The raw authentic ΔE measurement matrix
is restricted by the originating facility and available to editors/reviewers under
controlled access on request (see `data/README_DATA.md`).

## License
Code: MIT. Derived data: CC BY 4.0. See `LICENSE`.
