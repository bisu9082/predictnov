#!/usr/bin/env python3
# predictnov — Phase 1 revision computations for ACS Sensors reviewer defense
# Deps: numpy pandas scipy scikit-learn   (NO rdkit / torch needed)
# Edit DATA to your deltaE folder, then:  python3 phase1_revision.py
import numpy as np, pandas as pd, json, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier, NearestCentroid
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import wilcoxon, spearmanr
warnings.filterwarnings("ignore")

rng = np.random.RandomState(20260718)

NOV = ["A-230","A-232","A-234","A-242"]
FAM = {**{a:"G-series" for a in ["DMMP","GA","GB","GD","GF","VX"]},
       **{a:"blister/blood" for a in ["AC","CG","CK","HD","HN","L","PS"]},
       **{a:"Novichok" for a in NOV}}

# ---- data ----
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived")                       # redistributed derived data
RAWP=os.path.join(ROOT,"data","processed","integrated_17compounds.csv")   # access-controlled, not redistributed
STRUCT=os.path.join(ROOT,"data","processed","structures.json") # agent-tag -> SMILES, built from the PubChem CIDs in SI Table S1; not redistributed
df = pd.read_csv(RAWP)
df = df[df["Concentration"]>0].reset_index(drop=True)
ycols = [c for c in df.columns if c.startswith("Dye")]
Y = df[ycols].values.astype(float)
SA = df["Agent"].values; SC = df["Concentration"].values.astype(float)
AG = list(dict.fromkeys(SA))                     # 17 agents in order
non = [a for a in AG if a not in NOV]

# ---- DFT descriptors (analyte features); HD missing -> impute by train mean ----
dft = pd.read_csv(os.path.join(DER,"dft_results.csv")).set_index("tag")
DN = ["homo_ev","lumo_ev","mu_ev","eta_ev","omega_ev","softness"]
DFT = np.array([dft.loc[a,DN].astype(float).values if a in dft.index else [np.nan]*len(DN) for a in AG])
aidx = {a:i for i,a in enumerate(AG)}

def feat_matrix(train_agents):
    fm = np.array([a in train_agents for a in AG])
    R = DFT.copy()
    if np.isnan(R).any():
        cm = np.nanmean(R[fm],0); ii = np.where(np.isnan(R)); R[ii] = np.take(cm,ii[1])
    R = StandardScaler().fit(R[fm]).transform(R)
    Xs = np.vstack([R[aidx[a]] for a in SA])
    conc = np.log10(SC).reshape(-1,1)
    conc = StandardScaler().fit(conc[np.isin(SA,list(train_agents))]).transform(conc)
    return np.hstack([Xs, conc])

def rmse_rows(A,B): return np.sqrt(np.mean((A-B)**2, axis=1))

tr = np.isin(SA, non); te = np.isin(SA, NOV)

print("="*68); print("A. BASELINES under Leave-Novichok-Family-Out (LNFO)"); print("="*68)
res = {}
# proposed DFT-GP
X = feat_matrix(set(non)); ys = StandardScaler().fit(Y[tr])
gp = GaussianProcessRegressor(kernel=C(1.,(1e-2,1e2))*RBF(1.,(1e-1,1e2))+WhiteKernel(1.,(1e-3,1e1)),
                              normalize_y=True, alpha=1e-6, n_restarts_optimizer=3, random_state=0).fit(X[tr], ys.transform(Y[tr]))
Yhat_gp = ys.inverse_transform(gp.predict(X[te]))
res["DFT-GP (proposed)"] = rmse_rows(Y[te], Yhat_gp)

# global mean baseline (pools all concentrations)
res["Global mean"] = rmse_rows(Y[te], np.tile(Y[tr].mean(0),(te.sum(),1)))

# *** concentration-matched mean baseline (key) ***
concmatch = np.zeros_like(Y[te])
for i,c in enumerate(SC[te]):
    mask = tr & (SC==c)
    concmatch[i] = Y[mask].mean(0)
res["Concentration-matched mean"] = rmse_rows(Y[te], concmatch)

# nearest-neighbour (same concentration) in DFT space
Xa = feat_matrix(set(non))
nnpred = np.zeros_like(Y[te])
te_idx = np.where(te)[0]
for j,i in enumerate(te_idx):
    c = SC[i]; cand = np.where(tr & (SC==c))[0]
    d = [np.linalg.norm(Xa[i,:-1]-Xa[k,:-1]) for k in cand]   # exclude conc dim
    nnpred[j] = Y[cand[int(np.argmin(d))]]
res["Nearest-neighbour (same conc)"] = rmse_rows(Y[te], nnpred)

# Ridge / PLS / kNN regression (analyte DFT + logconc -> 58ch)
for name, mdl in [("Ridge", Ridge(alpha=10.0)),
                  ("PLS (n=3)", PLSRegression(n_components=3)),
                  ("kNN reg (k=3)", KNeighborsRegressor(n_neighbors=3))]:
    m = mdl.fit(X[tr], ys.transform(Y[tr]))
    yp = ys.inverse_transform(np.asarray(m.predict(X[te])))
    res[name] = rmse_rows(Y[te], yp)

# low-rank (rank-3 SVD reconstruction of training response, mean model)
U,s,Vt = np.linalg.svd(Y[tr]-Y[tr].mean(0), full_matrices=False)
lowrank = np.tile(Y[tr].mean(0),(te.sum(),1))    # rank-0 (=global mean); report as sanity
res["Low-rank (rank-0=mean)"] = rmse_rows(Y[te], lowrank)

print(f"{'baseline/model':32s}  LNFO mean RMSE   vs concentration-matched")
cm_mean = res["Concentration-matched mean"].mean()
for k,v in res.items():
    print(f"  {k:30s}  {v.mean():6.3f}          {'(reference)' if 'Concentration' in k else f'Δ={cm_mean-v.mean():+.3f}'}")
gp_vs_cm = res["Concentration-matched mean"].mean() - res["DFT-GP (proposed)"].mean()
print(f"\n>>> KEY: DFT-GP beats concentration-matched mean by Δ={gp_vs_cm:+.3f} ΔE "
      f"({'still positive' if gp_vs_cm>0 else 'GAIN DISAPPEARS'})")

print("\n"+"="*68); print("B. MULTI-CLASSIFIER downstream identity test (predicted A-series)"); print("="*68)
scal = StandardScaler().fit(Y)                    # standardize on all measured
Yz = scal.transform(Y); Yhat_z = scal.transform(Yhat_gp)
pca = PCA(n_components=10, random_state=0).fit(Yz)    # reduce 58->10 to avoid singular covariance
Ztr = pca.transform(Yz); Zhat = pca.transform(Yhat_z)
famlab = np.array([FAM[a] for a in SA]); aglab = SA
def mk(): return {"LDA":LinearDiscriminantAnalysis(),
        "QDA (Mahalanobis-like)":QuadraticDiscriminantAnalysis(reg_param=0.2),
        "SVM (RBF)":SVC(kernel="rbf",C=10,gamma="scale"),
        "RandomForest":RandomForestClassifier(300,random_state=0),
        "NearestCentroid":NearestCentroid(),
        "kNN (k=3)":KNeighborsClassifier(3)}
print(f"{'classifier':24s}  ->Novichok(fam)  nerve-triage   agent top-1   (of 16)   [PCA-10]")
Bsum={}
for name in mk():
    cf = mk()[name].fit(Ztr, famlab); pf = cf.predict(Zhat)
    nov = int(np.sum(pf=="Novichok")); nerve = int(np.sum(np.isin(pf,["Novichok","G-series"])))
    try:
        ca = mk()[name].fit(Ztr, aglab); pa = ca.predict(Zhat)
        agt = int(np.sum(pa==SA[te]))
    except Exception: agt = -1
    Bsum[name]={"novichok":nov,"nerve":nerve,"agent_top1":agt}
    print(f"  {name:22s}  {nov:2d}/16          {nerve:2d}/16         {agt:2d}/16")
allzero = all(v["novichok"]==0 for v in Bsum.values())
print(f"\n>>> 0/16 as Novichok holds across ALL {len(Bsum)} classifiers: {allzero}")

print("\n"+"="*68); print("C. AGENT-LEVEL statistics (independent unit = 4 agents)"); print("="*68)
pa_gp = pd.Series(res["DFT-GP (proposed)"], index=SA[te]).groupby(level=0).mean()
pa_cm = pd.Series(res["Concentration-matched mean"], index=SA[te]).groupby(level=0).mean()
pa_gm = pd.Series(res["Global mean"], index=SA[te]).groupby(level=0).mean()
print("per-agent LNFO RMSE:")
print(f"  {'agent':8s} DFT-GP  conc-match  global-mean")
for a in NOV: print(f"  {a:8s} {pa_gp[a]:6.2f}  {pa_cm[a]:9.2f}  {pa_gm[a]:10.2f}")
d_gp_cm = np.array([pa_cm[a]-pa_gp[a] for a in NOV])   # positive = GP better than conc-matched
print(f"\nagent-level DFT-GP vs concentration-matched: differences = {np.round(d_gp_cm,3)}")
print(f"  mean Δ={d_gp_cm.mean():+.3f}, all four positive: {bool((d_gp_cm>0).all())}")
try:
    w,pw = wilcoxon(d_gp_cm); print(f"  Wilcoxon (n=4): W={w:.1f}, p={pw:.3f}  (note: n=4, low power)")
except Exception as e: print("  Wilcoxon n/a:", e)
# agent-block bootstrap CI of mean difference (resample the 4 agents)
boot = np.array([np.mean(rng.choice(d_gp_cm, 4, replace=True)) for _ in range(5000)])
print(f"  agent-block bootstrap 95% CI of mean Δ: [{np.percentile(boot,2.5):+.3f}, {np.percentile(boot,97.5):+.3f}]")
# Cohen's d at agent level (paired)
dz = d_gp_cm.mean()/ (d_gp_cm.std(ddof=1)+1e-9)
print(f"  agent-level paired Cohen's d = {dz:.3f}")

out = {"baselines_LNFO_meanRMSE":{k:round(float(v.mean()),3) for k,v in res.items()},
       "DFTGP_minus_concmatched":round(float(gp_vs_cm),3),
       "classifiers":Bsum, "zero16_all_classifiers":bool(allzero),
       "agent_level":{"per_agent_DFTGP":{a:round(float(pa_gp[a]),2) for a in NOV},
                      "per_agent_concmatched":{a:round(float(pa_cm[a]),2) for a in NOV},
                      "mean_delta_vs_concmatched":round(float(d_gp_cm.mean()),3),
                      "bootstrap95":[round(float(np.percentile(boot,2.5)),3),round(float(np.percentile(boot,97.5)),3)],
                      "cohens_d_agentlevel":round(float(dz),3)}}
json.dump(out, open(os.path.join(DER,"phase1_results.json"),"w"), indent=1, ensure_ascii=False)
print("\nSaved phase1_results.json")
