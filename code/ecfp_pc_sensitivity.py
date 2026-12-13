#!/usr/bin/env python3
"""R1-M3: sensitivity of LNFO GP results to the number of retained principal components
for the high-dimensional representations (ECFP, ChemBERTa, MolFormer). Same pipeline as
code/harden.py (standardize on training agents -> PCA on training agents -> + log-conc ->
multi-output GP). SI Note S11, Table S16. Run from the repository root with the access-controlled
raw matrix at data/processed/integrated_17compounds.csv:  python code/ecfp_pc_sensitivity.py
Output: data/derived/ecfp_pc_sensitivity.json"""
import sys, json, numpy as np, pandas as pd, warnings, os
warnings.filterwarnings("ignore")
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
HERE=os.path.join(ROOT,"data","derived")
NOV=["A-230","A-232","A-234","A-242"]
df=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else os.path.join(ROOT,"data","processed","integrated_17compounds.csv")); df=df[df["Concentration"]>0].reset_index(drop=True)
yc=[c for c in df.columns if c.startswith("Dye")]; Y=df[yc].values.astype(float)
SA=df["Agent"].values; SC=df["Concentration"].values.astype(float)
AG=list(dict.fromkeys(SA)); aidx={a:i for i,a in enumerate(AG)}
E=np.load(os.path.join(HERE,"feats.npz"),allow_pickle=True); ea=list(E["agents"])
def emb(n): return E[n].astype(float)[[ea.index(a) for a in AG]]
# integrity check: the public predicted-fingerprint file must describe the same held-out
# rows, in the same order, as the restricted raw matrix loaded above. The measured values
# themselves are NOT redistributed, so only the row identities are cross-checked here.
P=np.load(os.path.join(HERE,"pred_fingerprints.npz"),allow_pickle=True)
chk=[]
for a,c in zip(P["agent"],P["conc"]):
    chk.append(int(((SA==a)&(SC==c)).sum()))
te=np.isin(SA,NOV); tr=~te; trag=set(a for a in AG if a not in NOV)
def rmse(A,B): return np.sqrt(np.mean((A-B)**2,axis=1))
def gp(): return GaussianProcessRegressor(kernel=C(1.,(1e-2,1e2))*RBF(1.,(1e-1,1e2))+WhiteKernel(1.,(1e-3,1e1)),
            normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=0)
def feat(R,ncomp):
    fm=np.array([a in trag for a in AG]); R=StandardScaler().fit(R[fm]).transform(R)
    ev=None
    if ncomp is not None:
        p=PCA(n_components=ncomp,random_state=0).fit(R[fm]); ev=float(p.explained_variance_ratio_.sum()); R=p.transform(R)
    Xs=np.vstack([R[aidx[a]] for a in SA]); cc=np.log10(SC).reshape(-1,1)
    cc=StandardScaler().fit(cc[tr]).transform(cc); return np.hstack([Xs,cc]),ev
cmP=np.vstack([Y[tr&(SC==c)].mean(0) for c in SC[te]])
cm=float(rmse(Y[te],cmP).mean()); mn=float(rmse(Y[te],np.tile(Y[tr].mean(0),(te.sum(),1))).mean())
out={"integrity_rows_matched_in_raw_matrix":[min(chk),max(chk)],"concmatch_LNFO":round(cm,3),"mean_LNFO":round(mn,3),"results":{}}
for name in ["ecfp","chemberta","molformer"]:
    R=emb(name); res={}
    for k in [2,3,5,8,10,12,None]:
        X,ev=feat(R,k); ys=StandardScaler().fit(Y[tr])
        g=gp().fit(X[tr],ys.transform(Y[tr])); r=rmse(Y[te],ys.inverse_transform(g.predict(X[te])))
        res["all_features" if k is None else f"pc{k}"]={"rmse":round(float(r.mean()),3),
            "explained_var":None if ev is None else round(ev,3),"beats_concmatch":bool(r.mean()<cm)}
    out["results"][name]=res
json.dump(out,open(os.path.join(HERE,"ecfp_pc_sensitivity.json"),"w"),indent=1)
print(json.dumps(out,indent=1))
