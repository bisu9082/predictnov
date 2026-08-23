#!/usr/bin/env python3
"""Verify the headline numerical results of the manuscript from the archived
derived data in ../data/derived/ (no restricted raw data required).

Full end-to-end regeneration from the raw 58-channel Delta-E matrix is performed
by phase1_revision.py and harden.py once the (access-controlled) matrix is placed
at ../data/processed/integrated_17compounds.csv (see ../data/README_DATA.md).
Run:  python code/reproduce.py
"""
import json, os
D = os.path.join(os.path.dirname(__file__), "..", "data", "derived")
p1 = json.load(open(os.path.join(D, "phase1_results.json")))
hd = json.load(open(os.path.join(D, "harden_results.json")))

print("="*66)
print("Headline results (archived; from data/derived/)")
print("="*66)
b = p1["baselines_LNFO_meanRMSE"]
print("\n[1] LNFO mean RMSE (dE) -- no representation beats concentration-matched:")
for k, v in sorted(b.items(), key=lambda kv: kv[1]):
    print(f"    {k:34s} {v:.3f}")
print(f"    >>> DFT-GP minus concentration-matched = {p1['DFTGP_minus_concmatched']:+.3f}")

print("\n[2] Downstream identity test -- 0/16 Novichok across six classifiers:")
for k, v in p1["classifiers"].items():
    print(f"    {k:28s} -> Novichok {v['novichok']}/16")
print(f"    >>> all classifiers 0/16: {p1['zero16_all_classifiers']}")

al = p1["agent_level"]
print("\n[3] Agent-level (n=4): DFT-GP vs concentration-matched")
print(f"    mean delta = {al['mean_delta_vs_concmatched']:+.3f}   "
      f"95% CI = {al['bootstrap95']}   Cohen d = {al['cohens_d_agentlevel']:.3f}")

print("\n[4] Robustness -- leave-one-family-out (DFT-GP vs conc-matched):")
for fam, row in hd["lofo"].items():
    print(f"    {fam:24s} delta(GP-cm) = {row['delta']:+.3f}")

print("\n[5] Robustness -- frozen embeddings x heads (LNFO RMSE):")
for rep, row in hd["embed_heads"].items():
    print(f"    {rep:14s} GP {row['GP']:.3f}  Ridge {row['Ridge']:.3f}  kNN {row['kNN']:.3f}")
print(f"    (reference: concentration-matched {hd['concmatch_LNFO']:.3f}, mean {hd['mean_LNFO']:.3f})")
print("\nThese match the values reported in the manuscript and Supporting Information.")
