#!/usr/bin/env python3
"""Revision 2, supplementary material for the response letter.
  python code/r2_calc2.py [part]    part in {extras, lofo, folds, all}
extras : relative improvements on identical metrics, per-agent R2, bootstrap CI on dRMSE,
         distance of each prediction to the authentic Novichok centroid, and sum-dE compression.
lofo   : leave-one-family-out recognition for every family (does family holdout fail for the
         accessible families too?), i.e. target-family difficulty control.
folds  : exact training-set composition and size of every fold used in the positive control
         and in the headline leave-Novichok-family-out split.
Outputs: data/derived/r2_extras.json, r2_lofo_recognition.json, r2_fold_composition.json
"""
import os, sys, json, warnings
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
PART=sys.argv[1] if len(sys.argv)>1 else "all"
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
def feat(train_agents):
    fm=np.array([a in train_agents for a in AG]); R=DFT.copy()
    if np.isnan(R).any():
        cm=np.nanmean(R[fm],0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
    R=StandardScaler().fit(R[fm]).transform(R); Xs=np.vstack([R[aidx[a]] for a in SA])
    cc=np.log10(SC).reshape(-1,1); tr=np.isin(SA,list(train_agents))
    return np.hstack([Xs,StandardScaler().fit(cc[tr]).transform(cc)])
def joint_pred(tra,te):
    tr=np.isin(SA,list(tra)); X=feat(tra); ys=StandardScaler().fit(Y[tr])
    return ys.inverse_transform(gp().fit(X[tr],ys.transform(Y[tr])).predict(X[te]))
pair={}
for i,c in enumerate(ycols):
    b=c[:-2] if c.endswith(("_N","_U")) else c; pair.setdefault(b,{})[c[-1]]=i
dyes=[b for b,v in pair.items() if "N" in v and "U" in v]
def dyewise_pred(tra,te):
    tr=np.isin(SA,list(tra)); X=feat(tra); P=np.zeros((te.sum(),Y.shape[1]))
    for b in dyes:
        cols=[pair[b]["N"],pair[b]["U"]]; ys=StandardScaler().fit(Y[tr][:,cols])
        P[:,cols]=ys.inverse_transform(gp().fit(X[tr],ys.transform(Y[tr][:,cols])).predict(X[te]))
    return P
def concm_pred(tra,te):
    tr=np.isin(SA,list(tra)); return np.vstack([Y[tr&(SC==c)].mean(0) for c in SC[te]])
rp=lambda T,P: float(np.sqrt(((T-P)**2).mean()))            # pooled RMSE
rs=lambda T,P: float(np.sqrt(((T-P)**2).mean(1)).mean())    # per-sample mean RMSE
r2p=lambda T,P: float(1-((T-P)**2).sum()/((T-T.mean())**2).sum())
def r2vw(T,P):
    ss=((T-P)**2).sum(0); st=((T-T.mean(0))**2).sum(0); w=st/st.sum()
    with np.errstate(divide='ignore',invalid='ignore'): r=1-ss/st
    return float(np.nansum(np.where(st>0,r*w,0)))
scal=StandardScaler().fit(Y); pca=PCA(n_components=10,random_state=0).fit(scal.transform(Y)); Z=pca.transform(scal.transform(Y))
fam=np.array([FAM[a] for a in SA])
def mk(): return {"LDA":LDA(),"QDA":QDA(reg_param=0.2),"SVM (RBF)":SVC(kernel="rbf",C=10,gamma="scale"),
    "Random forest":RandomForestClassifier(300,random_state=0),"Nearest centroid":NearestCentroid(),"k-NN (k=3)":KNeighborsClassifier(3)}
CLF={k:v.fit(Z,fam) for k,v in mk().items()}
def recog(P,true_agents):
    Zp=pca.transform(scal.transform(P)); tf=np.array([FAM[a] for a in true_agents]); out={}
    for k,c in CLF.items(): out[k]=int((c.predict(Zp)==tf).sum())
    return out
te=np.isin(SA,NOV); train=[a for a in AG if a not in NOV]; Yt=Y[te]; agt=SA[te]
os.makedirs(DER,exist_ok=True)

if PART in ("extras","all"):
    P={"concentration_matched":concm_pred(train,te),"joint_DFT_GP":joint_pred(train,te),
       "dyewise_DFT_GP":dyewise_pred(train,te),"uninformed_mean":np.tile(Y[np.isin(SA,train)].mean(0),(te.sum(),1))}
    base=P["concentration_matched"]; out={"relative_to_concentration_matched_percent":{},"per_agent_r2_pooled":{},
        "dRMSE_boot95":{},"distance_to_authentic_novichok_centroid_pca10":{},"sum_dE_at_500uM":{}}
    for k,v in P.items():
        out["relative_to_concentration_matched_percent"][k]={
            "rmse_per_sample_mean":round(100*(rs(Yt,base)-rs(Yt,v))/rs(Yt,base),2),
            "rmse_pooled":round(100*(rp(Yt,base)-rp(Yt,v))/rp(Yt,base),2)}
        out["per_agent_r2_pooled"][k]={a:round(r2p(Yt[agt==a],v[agt==a]),4) for a in NOV}
    rng=np.random.default_rng(0)
    for k in ["joint_DFT_GP","dyewise_DFT_GP"]:
        ds=[];dp=[]
        for _ in range(10000):
            s=rng.choice(NOV,4,replace=True); m=np.concatenate([np.where(agt==a)[0] for a in s])
            ds.append(rs(Yt[m],base[m])-rs(Yt[m],P[k][m])); dp.append(rp(Yt[m],base[m])-rp(Yt[m],P[k][m]))
        out["dRMSE_boot95"][k]={"per_sample_mean":[round(rs(Yt,base)-rs(Yt,P[k]),3),
            [round(float(np.percentile(ds,2.5)),3),round(float(np.percentile(ds,97.5)),3)]],
            "pooled":[round(rp(Yt,base)-rp(Yt,P[k]),3),
            [round(float(np.percentile(dp,2.5)),3),round(float(np.percentile(dp,97.5)),3)]]}
    cen=Z[te].mean(0)                       # authentic Novichok centroid in the classifier space
    d=lambda M: float(np.linalg.norm(pca.transform(scal.transform(M))-cen,axis=1).mean())
    out["distance_to_authentic_novichok_centroid_pca10"]={**{k:round(d(v),3) for k,v in P.items()},
        "authentic_novichok_samples":round(float(np.linalg.norm(Z[te]-cen,axis=1).mean()),3),
        "authentic_accessible_samples":round(float(np.linalg.norm(Z[~te]-cen,axis=1).mean()),3)}
    hi=(SC[te]==500)
    out["sum_dE_at_500uM"]={"measured":{a:round(float(Yt[(agt==a)&hi].sum()),1) for a in NOV},
        **{k:{a:round(float(v[(agt==a)&hi].sum()),1) for a in NOV} for k,v in P.items()}}
    json.dump(out,open(os.path.join(DER,"r2_extras.json"),"w"),indent=1); print(json.dumps(out,indent=1))

if PART in ("lofo","all"):
    out={}
    for f in ["Novichok","G/V organophosphorus","blister/blood/choking"]:
        hold=[a for a in AG if FAM[a]==f]; tra=[a for a in AG if FAM[a]!=f]; m=np.isin(SA,hold)
        Pj=joint_pred(tra,m); Pd=dyewise_pred(tra,m); Pc=concm_pred(tra,m)
        out[f]={"held_out_agents":hold,"n_training_agents":len(tra),"n_test_samples":int(m.sum()),
            "rmse_per_sample_mean":{"concentration_matched":round(rs(Y[m],Pc),3),"joint_DFT_GP":round(rs(Y[m],Pj),3),"dyewise_DFT_GP":round(rs(Y[m],Pd),3)},
            "correct_family_recognition":{"joint_DFT_GP":recog(Pj,SA[m]),"dyewise_DFT_GP":recog(Pd,SA[m]),
                "concentration_matched":recog(Pc,SA[m]),"authentic_measured":recog(Y[m],SA[m])}}
        print(f,json.dumps(out[f]),flush=True)
    json.dump(out,open(os.path.join(DER,"r2_lofo_recognition.json"),"w"),indent=1)

if PART in ("folds","all"):
    acc=[a for a in AG if a not in NOV]
    out={"headline_leave_Novichok_family_out":{"training_agents":acc,"n_training_agents":len(acc),
            "test_agents":NOV,"n_test_samples":int(te.sum()),"novichok_in_regression_training":False},
         "interpolation_positive_control":{"design":"leave-one-accessible-agent-out",
            "folds":[{"held_out":h,"training_agents":[a for a in acc if a!=h],"n_training_agents":len(acc)-1,
                      "n_test_samples":int((SA==h).sum())} for h in acc],
            "novichok_in_regression_training":False},
         "size_matched_out_of_family_control":{"design":"drop one accessible agent, train on the remaining 12, predict all four Novichok agents",
            "n_training_agents":12,"n_subsets":len(acc),"n_test_samples":int(te.sum())},
         "classifier_training":{"trained_on":"all 17 authentic agents, 68 samples","pipeline":"standardize on measured, PCA-10, six classifiers"}}
    json.dump(out,open(os.path.join(DER,"r2_fold_composition.json"),"w"),indent=1)
    print(json.dumps({k:(v if k!="interpolation_positive_control" else {"design":v["design"],"n_folds":len(v["folds"]),"n_training_agents_each":v["folds"][0]["n_training_agents"]}) for k,v in out.items()},indent=1))
