#!/usr/bin/env python3
"""PLS with CV-selected latent variables (SI Table S8) and GP uncertainty
calibration (Fig 5), from the raw matrix at ../data/processed/ .
Run from repo root: python code/add_calc.py"""
import numpy as np, pandas as pd, json, warnings, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
DATA=os.path.join(os.path.dirname(__file__),"..","data"); NOV=["A-230","A-232","A-234","A-242"]
df=pd.read_csv(f"{DATA}/processed/integrated_17compounds.csv"); df=df[df["Concentration"]>0].reset_index(drop=True)
yc=[c for c in df.columns if c.startswith("Dye")]; Y=df[yc].values.astype(float)
SA=df["Agent"].values; SC=df["Concentration"].values.astype(float)
AG=list(dict.fromkeys(SA)); aidx={a:i for i,a in enumerate(AG)}; non=[a for a in AG if a not in NOV]
dft=pd.read_csv(f"{DATA}/derived/dft_results.csv").set_index("tag")
DN=["homo_ev","lumo_ev","mu_ev","eta_ev","omega_ev","softness"]
DFT=np.array([dft.loc[a,DN].astype(float).values if a in dft.index else [np.nan]*len(DN) for a in AG])
def feat(tr):
    fm=np.array([a in tr for a in AG]); R=DFT.copy()
    if np.isnan(R).any():
        cm=np.nanmean(R[fm],0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
    R=StandardScaler().fit(R[fm]).transform(R); Xs=np.vstack([R[aidx[a]] for a in SA])
    cc=StandardScaler().fit(np.log10(SC).reshape(-1,1)[np.isin(SA,list(tr))]).transform(np.log10(SC).reshape(-1,1))
    return np.hstack([Xs,cc])
def rr(A,B): return np.sqrt(np.mean((A-B)**2,axis=1))
tr=np.isin(SA,non); te=np.isin(SA,NOV); X=feat(set(non))
def cvk(k):
    e=[]
    for a in non:
        itr=np.isin(SA,[x for x in non if x!=a]); iva=np.isin(SA,[a])
        m=PLSRegression(n_components=k).fit(X[itr],Y[itr]); e.append(rr(Y[iva],np.asarray(m.predict(X[iva]))).mean())
    return float(np.mean(e))
cvs={k:cvk(k) for k in range(1,X.shape[1]+1)}; kb=min(cvs,key=cvs.get)
pls=PLSRegression(n_components=kb).fit(X[tr],Y[tr]); pls_lnfo=float(rr(Y[te],np.asarray(pls.predict(X[te]))).mean())
cm=np.zeros_like(Y[te])
for i,c in enumerate(SC[te]): cm[i]=Y[tr&(SC==c)].mean(0)
cm_lnfo=float(rr(Y[te],cm).mean())
gp=GaussianProcessRegressor(kernel=C(1.,(1e-2,1e2))*RBF(1.,(1e-1,1e2))+WhiteKernel(1.,(1e-3,1e1)),
    normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=0).fit(X[tr],Y[tr])
mu,std=gp.predict(X[te],return_std=True); std=np.asarray(std); unc=std.mean(1) if std.ndim>1 else std
err=rr(Y[te],mu); rho=float(spearmanr(unc,err)[0])
print(f"PLS k={kb} LNFO={pls_lnfo:.3f} vs conc-matched={cm_lnfo:.3f} | GP unc {unc.min():.2f}-{unc.max():.2f}, err {err.min():.2f}-{err.max():.2f}, rho={rho:.3f}")
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":300,"savefig.dpi":300})
fig,ax=plt.subplots(figsize=(3.4,3.0)); lim=float(max(err.max(),unc.max())*1.1)
ax.plot([0,lim],[0,lim],"--",color="0.6",lw=1,label="perfect calibration (y=x)")
fc={"A-230":"#56B4E9","A-232":"#0072B2","A-234":"#009E73","A-242":"#D55E00"}
for a in NOV:
    m=(SA[te]==a); ax.scatter(unc[m],err[m],s=26,color=fc[a],edgecolor="k",lw=0.4,label=a,zorder=3)
ax.set_xlabel("GP predicted uncertainty ($\\Delta E$)"); ax.set_ylabel("actual error ($\\Delta E$)")
ax.set_xlim(0,lim); ax.set_ylim(0,lim); ax.set_aspect("equal"); ax.legend(frameon=False,fontsize=6,loc="upper right")
ax.text(0.97,0.04,f"Spearman $\\rho$={rho:.2f}",transform=ax.transAxes,ha="right",fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(__file__),"..","figures","Fig5_calibration.png"))
json.dump({"pls":{"chosen_ncomp":int(kb),"cv_rmse_by_k":{int(k):round(v,3) for k,v in cvs.items()},
  "pls_LNFO_rmse":round(pls_lnfo,3),"concmatched_LNFO":round(cm_lnfo,3)},
  "gp_calibration":{"spearman_unc_err":round(rho,3),"unc_min":round(float(unc.min()),2),
  "unc_max":round(float(unc.max()),2),"err_min":round(float(err.min()),2),"err_max":round(float(err.max()),2)}},
  open(os.path.join(os.path.dirname(__file__),"..","data","derived","add_calc_results.json"),"w"),indent=1)
print("wrote figures/Fig5_calibration.png and data/derived/add_calc_results.json")
