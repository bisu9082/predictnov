#!/usr/bin/env python3
"""Revision 2: output-grouping / capacity control.
Fits the same DFT-GP under three output groupings on the identical leave-Novichok-family-out split
  joint        : 1 GP, 58 outputs           (as published)
  dyewise      : 29 GPs, 2 outputs each     (Reviewer 1, round 1)
  channelwise  : 58 GPs, 1 output each      (capacity control, this round)
and reports every metric on the same 16 complete fingerprints.
  python code/r2_calc3.py      ->  data/derived/r2_grouping.json
"""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier

ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived")
RAWP=os.environ.get("R2_RAW",os.path.join(ROOT,"data","processed","integrated_17compounds.csv"))
NOV=["A-230","A-232","A-234","A-242"]
GV=["DMMP","GA","GB","GD","GF","VX"]; BB=["AC","CG","CK","HD","HN","L","PS"]
FAM={**{a:"G/V organophosphorus" for a in GV},**{a:"blister/blood/choking" for a in BB},**{a:"Novichok" for a in NOV}}
raw=pd.read_csv(RAWP); df=raw[raw["Concentration"]>0].reset_index(drop=True)
ycols=[c for c in df.columns if c.startswith("Dye")]
Y=df[ycols].values.astype(float); SA=df["Agent"].values; SC=df["Concentration"].values.astype(float)
AG=list(dict.fromkeys(SA)); aidx={a:i for i,a in enumerate(AG)}
dft=pd.read_csv(os.path.join(DER,"dft_results.csv")).set_index("tag")
DN=["homo_ev","lumo_ev","mu_ev","eta_ev","omega_ev","softness"]
DFT=np.array([dft.loc[a,DN].astype(float).values if a in dft.index else [np.nan]*6 for a in AG])
def gp(): return GaussianProcessRegressor(kernel=C(1.,(1e-2,1e2))*RBF(1.,(1e-1,1e2))+WhiteKernel(1.,(1e-3,1e1)),
        normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=0)
train=[a for a in AG if a not in NOV]; tr=np.isin(SA,train); te=np.isin(SA,NOV); Yt=Y[te]; agt=SA[te]
fm=np.array([a in train for a in AG]); R=DFT.copy()
if np.isnan(R).any():
    cm=np.nanmean(R[fm],0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
R=StandardScaler().fit(R[fm]).transform(R); Xs=np.vstack([R[aidx[a]] for a in SA])
cc=np.log10(SC).reshape(-1,1); X=np.hstack([Xs,StandardScaler().fit(cc[tr]).transform(cc)])
def fit_groups(groups):
    P=np.zeros((te.sum(),Y.shape[1]))
    for g in groups:
        ys=StandardScaler().fit(Y[tr][:,g])
        pr=np.asarray(gp().fit(X[tr],ys.transform(Y[tr][:,g])).predict(X[te])).reshape(-1,len(g))
        P[:,g]=ys.inverse_transform(pr)
    return P
pair={}
for i,c in enumerate(ycols):
    b=c[:-2] if c.endswith(("_N","_U")) else c; pair.setdefault(b,{})[c[-1]]=i
G={"joint_1GP_58out":[list(range(Y.shape[1]))],
   "dyewise_29GP_2out":[[v["N"],v["U"]] for v in pair.values() if "N" in v and "U" in v],
   "channelwise_58GP_1out":[[i] for i in range(Y.shape[1])]}
P={k:fit_groups(v) for k,v in G.items()}
P["concentration_matched"]=np.vstack([Y[tr&(SC==c)].mean(0) for c in SC[te]])
rp=lambda T,Q: float(np.sqrt(((T-Q)**2).mean()))
rs=lambda T,Q: float(np.sqrt(((T-Q)**2).mean(1)).mean())
r2p=lambda T,Q: float(1-((T-Q)**2).sum()/((T-T.mean())**2).sum())
def r2vw(T,Q):
    ss=((T-Q)**2).sum(0); st=((T-T.mean(0))**2).sum(0); w=st/st.sum()
    with np.errstate(divide='ignore',invalid='ignore'): r=1-ss/st
    return float(np.nansum(np.where(st>0,r*w,0)))
scal=StandardScaler().fit(Y); pca=PCA(n_components=10,random_state=0).fit(scal.transform(Y)); Z=pca.transform(scal.transform(Y))
fam=np.array([FAM[a] for a in SA])
CLF={k:v.fit(Z,fam) for k,v in {"LDA":LDA(),"QDA":QDA(reg_param=0.2),"SVM (RBF)":SVC(kernel="rbf",C=10,gamma="scale"),
     "Random forest":RandomForestClassifier(300,random_state=0),"Nearest centroid":NearestCentroid(),"k-NN (k=3)":KNeighborsClassifier(3)}.items()}
cen=Z[te].mean(0); hi=(SC[te]==500); base=P["concentration_matched"]; rng=np.random.default_rng(0)
out={"n_GP_models":{k:len(v) for k,v in G.items()},"metrics":{}}
for k,v in P.items():
    m={"n_gp_models":len(G[k]) if k in G else 0,"rmse_per_sample_mean":round(rs(Yt,v),3),"rmse_pooled":round(rp(Yt,v),3),
       "r2_pooled":round(r2p(Yt,v),4),"r2_channelwise_vw":round(r2vw(Yt,v),4),
       "rel_improvement_vs_cm_percent":round(100*(rs(Yt,base)-rs(Yt,v))/rs(Yt,base),2),
       "recognized_as_novichok_of16":{c:int((CLF[c].predict(pca.transform(scal.transform(v)))=="Novichok").sum()) for c in CLF},
       "mean_distance_to_authentic_novichok_centroid":round(float(np.linalg.norm(pca.transform(scal.transform(v))-cen,axis=1).mean()),3),
       "sum_dE_at_500uM":{a:round(float(v[(agt==a)&hi].sum()),1) for a in NOV}}
    if k!="concentration_matched":
        dr=[];ds=[]
        for _ in range(10000):
            s=rng.choice(NOV,4,replace=True); idx=np.concatenate([np.where(agt==a)[0] for a in s])
            dr.append(r2p(Yt[idx],v[idx])-r2p(Yt[idx],base[idx])); ds.append(rs(Yt[idx],base[idx])-rs(Yt[idx],v[idx]))
        m["dR2_pooled_vs_cm"]=round(m["r2_pooled"]-r2p(Yt,base),4)
        m["dR2_pooled_boot95"]=[round(float(np.percentile(dr,2.5)),4),round(float(np.percentile(dr,97.5)),4)]
        m["dRMSE_per_sample_boot95"]=[round(float(np.percentile(ds,2.5)),3),round(float(np.percentile(ds,97.5)),3)]
    out["metrics"][k]=m
out["reference"]={"authentic_novichok_mean_distance":round(float(np.linalg.norm(Z[te]-cen,axis=1).mean()),3),
                  "authentic_accessible_mean_distance":round(float(np.linalg.norm(Z[~te]-cen,axis=1).mean()),3),
                  "measured_sum_dE_at_500uM":{a:round(float(Yt[(agt==a)&hi].sum()),1) for a in NOV}}
np.savez(os.path.join(DER,"r2_grouping_predictions.npz"),**P,agent=agt,conc=SC[te],measured=Yt,channels=np.array(ycols))
json.dump(out,open(os.path.join(DER,"r2_grouping.json"),"w"),indent=1)
for k,m in out["metrics"].items():
    print(k,"| nGP",m["n_gp_models"],"| RMSE",m["rmse_per_sample_mean"],"| R2p",m["r2_pooled"],"| R2cw",m["r2_channelwise_vw"],
          "| rel%",m["rel_improvement_vs_cm_percent"],"| dist",m["mean_distance_to_authentic_novichok_centroid"],
          "| nov",sum(m["recognized_as_novichok_of16"].values()),"of 96")
print("ref",out["reference"])
