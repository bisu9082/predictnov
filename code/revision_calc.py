#!/usr/bin/env python3
"""Revision 1 analyses (SI Note S11, Tables S17-S18). Run from the repository root with the
access-controlled raw matrix at data/processed/integrated_17compounds.csv:  python code/revision_calc.py
A) authentic-Novichok recognition with the SAME pipeline as SI Table S11
   (standardize on all measured -> PCA-10 -> six classifiers, QDA reg_param=0.2)
B) agent-level (n=4) version of the dye-wise comparison + dye-level sensitivity.
Outputs (written to data/derived/): reviewer_authentic_clf_pca10.json, reviewer_dyewise_agent.json,
reviewer_dyewise_agent.csv"""
import numpy as np, pandas as pd, json, glob, os, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from scipy.stats import binomtest
OUT="data/derived" if os.path.isdir("data/derived") else "."

def find(name):
    for p in [name,"data/processed/"+name,"data/derived/"+name,os.path.expanduser("~/predictnov/data/derived/"+name),"/tmp/predictnov/"+name]:
        if os.path.exists(p): return p
    h=glob.glob("**/"+name,recursive=True); return h[0] if h else None
RAW,FEATS,DFTC=find("integrated_17compounds.csv"),find("feats.npz"),find("dft_results.csv")
assert RAW and FEATS and DFTC
NOV=["A-230","A-232","A-234","A-242"]
FAM={**{a:"G-series" for a in ["DMMP","GA","GB","GD","GF","VX"]},
     **{a:"blister/blood" for a in ["AC","CG","CK","HD","HN","L","PS"]},**{a:"Novichok" for a in NOV}}
raw=pd.read_csv(RAW); ycols=[c for c in raw.columns if c.startswith("Dye")]
df=raw[raw["Concentration"]>0].reset_index(drop=True)
Y=df[ycols].values.astype(float); SA=df["Agent"].values; SC=df["Concentration"].values.astype(float)
F=np.load(FEATS,allow_pickle=True); AG=list(map(str,F["agents"])); aidx={a:i for i,a in enumerate(AG)}
dft=pd.read_csv(DFTC).set_index("tag"); DN=["homo_ev","lumo_ev","mu_ev","eta_ev","omega_ev","softness"]
DFT=np.array([dft.loc[a,DN].astype(float).values if a in dft.index else [np.nan]*6 for a in AG])
train=[a for a in AG if a not in NOV]; fm=np.array([a in train for a in AG])
tr=np.isin(SA,train); te=np.isin(SA,NOV)

# ---------- A) authentic recognition, S11 pipeline ----------
Yz=StandardScaler().fit(Y).transform(Y); Z=PCA(n_components=10,random_state=0).fit(Yz).transform(Yz)
lab=np.array([FAM[a] for a in SA])
def mk(): return {"LDA":LDA(),"QDA":QDA(reg_param=0.2),"SVM":SVC(kernel="rbf",C=10,gamma="scale"),
    "RF":RandomForestClassifier(300,random_state=0),"NC":NearestCentroid(),"kNN":KNeighborsClassifier(3)}
ref={}
for nm in mk():
    try:
        p=mk()[nm].fit(Z,lab).predict(Z[te]); ref[nm]=f"{int((p=='Novichok').sum())}/{int(te.sum())}"
    except Exception as e: ref[nm]=f"err:{e.__class__.__name__}"
json.dump(ref,open(os.path.join(OUT,"reviewer_authentic_clf_pca10.json"),"w"),indent=1)
print("A) authentic Novichok recognized (S11 pipeline: std -> PCA10), resubstitution:"); print(ref)

# ---------- B) agent-level dye-wise ----------
def Xdft():
    R=DFT.copy()
    if np.isnan(R).any():
        cm=np.nanmean(R[fm],0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
    R=StandardScaler().fit(R[fm]).transform(R); Xs=np.vstack([R[aidx[a]] for a in SA])
    cc=np.log10(SC).reshape(-1,1); cc=StandardScaler().fit(cc[tr]).transform(cc); return np.hstack([Xs,cc])
X=Xdft()
def gpm(s=0):
    k=C(1,(1e-2,1e2))*RBF(1,(1e-1,1e2))+WhiteKernel(1,(1e-3,1e1))
    return GaussianProcessRegressor(kernel=k,normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=s)
pair={}
for i,c in enumerate(ycols):
    b=c[:-2] if c.endswith(("_N","_U")) else c; pair.setdefault(b,{})[c[-1]]=i
dyes=[b for b,v in pair.items() if "N" in v and "U" in v]
SAte=SA[te]; G=np.zeros((len(NOV),len(dyes))); Cm=np.zeros_like(G)
for j,b in enumerate(dyes):
    cols=[pair[b]["N"],pair[b]["U"]]; Yd=Y[:,cols]
    ys=StandardScaler().fit(Yd[tr]); g=gpm().fit(X[tr],ys.transform(Yd[tr]))
    Yh=ys.inverse_transform(g.predict(X[te])); bp=np.vstack([Yd[tr&(SC==c)].mean(0) for c in SC[te]])
    for i,a in enumerate(NOV):
        m=SAte==a
        G[i,j]=np.sqrt(((Yd[te][m]-Yh[m])**2).mean()); Cm[i,j]=np.sqrt(((Yd[te][m]-bp[m])**2).mean())
pd.DataFrame({"agent":NOV,"dftgp_mean_over_dyes":G.mean(1),"concmatched_mean_over_dyes":Cm.mean(1)}).to_csv(os.path.join(OUT,"reviewer_dyewise_agent.csv"),index=False)
d_agent=Cm.mean(1)-G.mean(1)   # positive = DFT-GP better
rng=np.random.default_rng(0); boot=np.array([rng.choice(d_agent,4,replace=True).mean() for _ in range(10000)])
d_dye=Cm.mean(0)-G.mean(0)       # per-dye, mean over agents
order=np.argsort(-d_dye); keep=lambda k: np.delete(d_dye,order[:k]).mean()
nwin=int((d_dye>0).sum()); sign_p=binomtest(nwin,len(dyes),0.5).pvalue
res=dict(agent_level_diff=dict(zip(NOV,np.round(d_agent,3).tolist())),
  mean_diff=round(float(d_agent.mean()),3),
  boot95=[round(float(np.percentile(boot,2.5)),3),round(float(np.percentile(boot,97.5)),3)],
  agents_where_GP_better=int((d_agent>0).sum()),
  dyes_where_GP_better=nwin, n_dyes=len(dyes), sign_test_p=round(float(sign_p),4),
  median_dye_diff=round(float(np.median(d_dye)),3), mean_dye_diff=round(float(d_dye.mean()),3),
  mean_dye_diff_excl_top1=round(float(keep(1)),3), mean_dye_diff_excl_top3=round(float(keep(3)),3),
  top3_dyes=[dyes[k] for k in order[:3]])
json.dump(res,open(os.path.join(OUT,"reviewer_dyewise_agent.json"),"w"),indent=1)
print("B) agent-level dye-wise (positive = DFT-GP better than conc-matched):"); print(json.dumps(res,indent=1))
print("\nsaved: reviewer_authentic_clf_pca10.json, reviewer_dyewise_agent.json, reviewer_dyewise_agent.csv")
