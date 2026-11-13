import numpy as np, pandas as pd, json, warnings
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
NOV=["A-230","A-232","A-234","A-242"]
FAMOF={**{a:"G-series" for a in ["DMMP","GA","GB","GD","GF","VX"]},
       **{a:"blister/blood" for a in ["AC","CG","CK","HD","HN","L","PS"]},
       **{a:"Novichok" for a in NOV}}
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived")                       # redistributed derived data
RAWP=os.path.join(ROOT,"data","processed","integrated_17compounds.csv")   # access-controlled, not redistributed
STRUCT=os.path.join(ROOT,"data","processed","structures.json") # agent-tag -> SMILES, built from the PubChem CIDs in SI Table S1; not redistributed
df=pd.read_csv(RAWP)
df=df[df["Concentration"]>0].reset_index(drop=True)
ycols=[c for c in df.columns if c.startswith("Dye")]
Y=df[ycols].values.astype(float); SA=df["Agent"].values; SC=df["Concentration"].values.astype(float)
AG=list(dict.fromkeys(SA)); aidx={a:i for i,a in enumerate(AG)}
# DFT
dft=pd.read_csv(os.path.join(DER,"dft_results.csv")).set_index("tag")
DN=["homo_ev","lumo_ev","mu_ev","eta_ev","omega_ev","softness"]
DFT=np.array([dft.loc[a,DN].astype(float).values if a in dft.index else [np.nan]*len(DN) for a in AG])
# embeddings
E=np.load(os.path.join(DER,"feats.npz"),allow_pickle=True); emb_ag=list(E["agents"])
def emb(name):  # align to AG order
    M=E[name].astype(float); idx=[emb_ag.index(a) for a in AG]; return M[idx]
REPS={"DFT":DFT,"ECFP":emb("ecfp"),"ChemBERTa":emb("chemberta"),"MolFormer":emb("molformer")}

def featmat(R, train_agents, ncomp=10):
    fm=np.array([a in train_agents for a in AG]); R=R.copy()
    if np.isnan(R).any():
        cm=np.nanmean(R[fm],0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
    R=StandardScaler().fit(R[fm]).transform(R)
    if R.shape[1]>ncomp:
        p=PCA(n_components=ncomp,random_state=0).fit(R[fm]); R=p.transform(R)
    Xs=np.vstack([R[aidx[a]] for a in SA])
    conc=np.log10(SC).reshape(-1,1); conc=StandardScaler().fit(conc[np.isin(SA,list(train_agents))]).transform(conc)
    return np.hstack([Xs,conc])
def rmse(A,B): return np.sqrt(np.mean((A-B)**2,axis=1))
def gp(): return GaussianProcessRegressor(kernel=C(1.,(1e-2,1e2))*RBF(1.,(1e-1,1e2))+WhiteKernel(1.,(1e-3,1e1)),
            normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=0)

def concmatch(tr,te):
    P=np.zeros_like(Y[te])
    for i,c in enumerate(SC[te]): P[i]=Y[tr&(SC==c)].mean(0)
    return P

print("="*70);print("A. LEAVE-ONE-FAMILY-OUT across all three families (DFT-GP)");print("="*70)
outA={}
print(f"{'held-out family':16s} {'n_te':>4} {'DFT-GP':>7} {'conc-match':>10} {'mean':>6}  {'Δ(GP-cm)':>8}")
for fam in ["G-series","blister/blood","Novichok"]:
    te=np.array([FAMOF[a]==fam for a in SA]); tr=~te
    trag=[a for a in AG if FAMOF[a]!=fam]
    X=featmat(REPS["DFT"],set(trag)); ys=StandardScaler().fit(Y[tr])
    g=gp().fit(X[tr],ys.transform(Y[tr])); yh=ys.inverse_transform(g.predict(X[te]))
    r_gp=rmse(Y[te],yh).mean()
    r_cm=rmse(Y[te],concmatch(tr,te)).mean()
    r_mn=rmse(Y[te],np.tile(Y[tr].mean(0),(te.sum(),1))).mean()
    outA[fam]={"n":int(te.sum()),"dftgp":round(r_gp,3),"concmatch":round(r_cm,3),"mean":round(r_mn,3),"delta":round(r_cm-r_gp,3)}
    print(f"{fam:16s} {te.sum():>4} {r_gp:>7.3f} {r_cm:>10.3f} {r_mn:>6.3f}  {r_cm-r_gp:>+8.3f}")

print("\n"+"="*70);print("B. FROZEN EMBEDDINGS x MULTIPLE HEADS (LNFO) — head-independence");print("="*70)
te=np.isin(SA,NOV); tr=~te; trag=[a for a in AG if a not in NOV]
cm=rmse(Y[te],concmatch(tr,te)).mean(); mn=rmse(Y[te],np.tile(Y[tr].mean(0),(te.sum(),1))).mean()
print(f"(reference: concentration-matched {cm:.3f}, uninformed mean {mn:.3f})")
print(f"{'representation':12s} {'GP':>7} {'Ridge':>7} {'kNN':>7}")
outB={}
for name in ["DFT","ECFP","ChemBERTa","MolFormer"]:
    X=featmat(REPS[name],set(trag)); ys=StandardScaler().fit(Y[tr])
    r={}
    g=gp().fit(X[tr],ys.transform(Y[tr])); r["GP"]=rmse(Y[te],ys.inverse_transform(g.predict(X[te]))).mean()
    rd=Ridge(alpha=10.).fit(X[tr],ys.transform(Y[tr])); r["Ridge"]=rmse(Y[te],ys.inverse_transform(rd.predict(X[te]))).mean()
    kn=KNeighborsRegressor(3).fit(X[tr],ys.transform(Y[tr])); r["kNN"]=rmse(Y[te],ys.inverse_transform(kn.predict(X[te]))).mean()
    outB[name]={k:round(float(v),3) for k,v in r.items()}
    print(f"{name:12s} {r['GP']:>7.3f} {r['Ridge']:>7.3f} {r['kNN']:>7.3f}")
json.dump({"lofo":outA,"embed_heads":outB,"concmatch_LNFO":round(float(cm),3),"mean_LNFO":round(float(mn),3)},
          open(os.path.join(DER,"harden_results.json"),"w"),indent=1)
print("\nsaved harden_results.json")
