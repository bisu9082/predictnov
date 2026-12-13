#!/usr/bin/env python3
"""Revision 2 analyses (Reviewer 2, round 2). Run from the repository root with the access-controlled
raw matrix at data/processed/integrated_17compounds.csv:
  python code/r2_calc.py [part]      part in {metrics, recog, origctl, matched, all}
Outputs (data/derived/): r2_metrics.json, r2_recognition.json, r2_positive_control.json
  metrics : held-out RMSE and R2 on the same 16 complete (58-channel) fingerprints for the
            concentration-matched baseline, the joint 58-output DFT-GP and the dye-wise DFT-GP
            (29 two-channel models reassembled into complete fingerprints); dR2 vs baseline with
            agent-block bootstrap.
  recog   : six-classifier recognition of the reassembled dye-wise fingerprints (S11 pipeline).
  origctl : composition of the interpolation positive control (reproduces 34/52 design check).
  matched : target-matched, size-matched family-shift control on the four Novichok agents.
"""
import os, sys, json, itertools, warnings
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
from sklearn.metrics import r2_score

ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived"); RAWP=os.environ.get("R2_RAW",os.path.join(ROOT,"data","processed","integrated_17compounds.csv"))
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

def gp():
    return GaussianProcessRegressor(kernel=C(1.,(1e-2,1e2))*RBF(1.,(1e-1,1e2))+WhiteKernel(1.,(1e-3,1e1)),
                                    normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=0)
def feat(train_agents):
    fm=np.array([a in train_agents for a in AG]); R=DFT.copy()
    if np.isnan(R).any():
        cm=np.nanmean(R[fm],0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
    R=StandardScaler().fit(R[fm]).transform(R); Xs=np.vstack([R[aidx[a]] for a in SA])
    cc=np.log10(SC).reshape(-1,1); tr=np.isin(SA,list(train_agents))
    cc=StandardScaler().fit(cc[tr]).transform(cc); return np.hstack([Xs,cc])
def joint_pred(train_agents,test_mask):
    tr=np.isin(SA,list(train_agents)); X=feat(train_agents); ys=StandardScaler().fit(Y[tr])
    g=gp().fit(X[tr],ys.transform(Y[tr])); return ys.inverse_transform(g.predict(X[test_mask]))
pair={}
for i,c in enumerate(ycols):
    b=c[:-2] if c.endswith(("_N","_U")) else c; pair.setdefault(b,{})[c[-1]]=i
dyes=[b for b,v in pair.items() if "N" in v and "U" in v]
def dyewise_pred(train_agents,test_mask):
    tr=np.isin(SA,list(train_agents)); X=feat(train_agents); P=np.zeros((test_mask.sum(),Y.shape[1]))
    for b in dyes:
        cols=[pair[b]["N"],pair[b]["U"]]; ys=StandardScaler().fit(Y[tr][:,cols])
        g=gp().fit(X[tr],ys.transform(Y[tr][:,cols])); P[:,cols]=ys.inverse_transform(g.predict(X[test_mask]))
    return P
def concm_pred(train_agents,test_mask):
    tr=np.isin(SA,list(train_agents)); return np.vstack([Y[tr&(SC==c)].mean(0) for c in SC[test_mask]])
def rmse_ps(T,P): return float(np.sqrt(((T-P)**2).mean(1)).mean())
def rmse_pool(T,P): return float(np.sqrt(((T-P)**2).mean()))
def r2_pool(T,P): return float(1-((T-P)**2).sum()/((T-T.mean())**2).sum())
def r2_vw(T,P): return float(r2_score(T,P,multioutput="variance_weighted"))

# classifiers: S11 pipeline (standardize on all measured, PCA-10, six classifiers)
scal=StandardScaler().fit(Y); pca=PCA(n_components=10,random_state=0).fit(scal.transform(Y)); Z=pca.transform(scal.transform(Y))
fam=np.array([FAM[a] for a in SA])
def mk(): return {"LDA":LDA(),"QDA":QDA(reg_param=0.2),"SVM (RBF)":SVC(kernel="rbf",C=10,gamma="scale"),
                  "Random forest":RandomForestClassifier(300,random_state=0),"Nearest centroid":NearestCentroid(),"k-NN (k=3)":KNeighborsClassifier(3)}
CLF_F={k:v.fit(Z,fam) for k,v in mk().items()}; CLF_A={}
for k,v in mk().items():
    try: CLF_A[k]=v.fit(Z,SA)
    except Exception: CLF_A[k]=None
def recog(P,true_agents):
    Zp=pca.transform(scal.transform(P)); out={}
    for k in CLF_F:
        pf=CLF_F[k].predict(Zp); res={"to_novichok":int((pf=="Novichok").sum()),
            "to_nerve":int(np.isin(pf,["Novichok","G/V organophosphorus"]).sum()),
            "correct_family":int((pf==np.array([FAM[a] for a in true_agents])).sum())}
        res["agent_top1"]=None if CLF_A[k] is None else int((CLF_A[k].predict(Zp)==np.array(true_agents)).sum())
        out[k]=res
    return out
te=np.isin(SA,NOV); train=[a for a in AG if a not in NOV]; Yt=Y[te]; agt=SA[te]
os.makedirs(DER,exist_ok=True)

if PART in ("metrics","recog","all"):
    P={"concentration_matched":concm_pred(train,te),"joint_DFT_GP":joint_pred(train,te),"dyewise_DFT_GP":dyewise_pred(train,te),
       "uninformed_mean":np.tile(Y[np.isin(SA,train)].mean(0),(te.sum(),1))}
    np.savez(os.path.join(DER,"r2_predictions.npz"),**{k:v for k,v in P.items()},agent=agt,conc=SC[te])
    M={}
    for k,v in P.items():
        M[k]={"rmse_per_sample_mean":round(rmse_ps(Yt,v),3),"rmse_pooled":round(rmse_pool(Yt,v),3),
              "r2_pooled":round(r2_pool(Yt,v),4),"r2_channelwise_vw":round(r2_vw(Yt,v),4),
              "per_agent_rmse_pooled":{a:round(rmse_pool(Yt[agt==a],v[agt==a]),3) for a in NOV}}
    base=P["concentration_matched"]; rng=np.random.default_rng(0); boot={}
    for k in ["joint_DFT_GP","dyewise_DFT_GP"]:
        d_pool=[];d_vw=[]
        for _ in range(10000):
            s=rng.choice(NOV,4,replace=True); m=np.concatenate([np.where(agt==a)[0] for a in s])
            d_pool.append(r2_pool(Yt[m],P[k][m])-r2_pool(Yt[m],base[m]))
            d_vw.append(r2_vw(Yt[m],P[k][m])-r2_vw(Yt[m],base[m]))
        M[k]["dR2_pooled_vs_cm"]=round(M[k]["r2_pooled"]-M["concentration_matched"]["r2_pooled"],4)
        M[k]["dR2_pooled_boot95"]=[round(float(np.percentile(d_pool,2.5)),4),round(float(np.percentile(d_pool,97.5)),4)]
        M[k]["dR2_vw_vs_cm"]=round(M[k]["r2_channelwise_vw"]-M["concentration_matched"]["r2_channelwise_vw"],4)
        M[k]["dR2_vw_boot95"]=[round(float(np.percentile(d_vw,2.5)),4),round(float(np.percentile(d_vw,97.5)),4)]
        M[k]["agents_better_than_cm_pooledRMSE"]=int(sum(M[k]["per_agent_rmse_pooled"][a]<M["concentration_matched"]["per_agent_rmse_pooled"][a] for a in NOV))
    json.dump(M,open(os.path.join(DER,"r2_metrics.json"),"w"),indent=1); print(json.dumps(M,indent=1))
    R={k:recog(v,agt) for k,v in P.items()}
    pub=np.load(os.path.join(DER,"pred_fingerprints.npz"),allow_pickle=True)
    R["published_joint_predictions_check"]=recog(pub["predicted"],pub["agent"])
    json.dump(R,open(os.path.join(DER,"r2_recognition.json"),"w"),indent=1)
    print(json.dumps({k:{c:v["to_novichok"] for c,v in d.items()} for k,d in R.items()},indent=1))

if PART in ("origctl","all"):
    acc=[a for a in AG if a not in NOV]; out={}
    for design,trainset in [("train_12_accessible",lambda h:[a for a in acc if a!=h]),("train_16_all_others",lambda h:[a for a in AG if a!=h])]:
        preds=[];tags=[]
        for h in acc:
            m=SA==h; preds.append(joint_pred(trainset(h),m)); tags+=list(SA[m])
        r=recog(np.vstack(preds),np.array(tags)); out[design]={k:v["correct_family"] for k,v in r.items()}; out[design]["n"]=len(tags)
    json.dump(out,open(os.path.join(DER,"r2_origctl.json"),"w"),indent=1); print(json.dumps(out,indent=1))

if PART in ("matched","all"):
    acc=[a for a in AG if a not in NOV]; rng=np.random.default_rng(0); res={"design":"target-matched, size-matched (12 training agents)","targets":{}}
    NDRAW=int(os.environ.get("NDRAW","13"))
    TG=os.environ.get('R2_TARGETS',','.join(NOV)).split(',')
    for t in [x for x in NOV if x in TG]:
        rng=np.random.default_rng(1000+NOV.index(t))   # per-target seed: draws do not depend on which targets are run
        others=[a for a in NOV if a!=t]; m=SA==t; res["targets"][t]={}
        conds={"out_of_family":[list(s) for s in itertools.combinations(acc,12)],                # all 13 subsets
               "in_family":[others+list(rng.choice(acc,9,replace=False)) for _ in range(NDRAW)]}   # 3 Novichok + 9 accessible
        for cname,subsets in conds.items():
            nov_hits=[];rm=[]
            for s in subsets:
                Pm=joint_pred(s,m); r=recog(Pm,SA[m])
                nov_hits.append({k:v["to_novichok"] for k,v in r.items()}); rm.append(rmse_ps(Y[m],Pm))
            res["targets"][t][cname]={"n_subsets":len(subsets),"rmse_mean":round(float(np.mean(rm)),3),
                "to_novichok_mean_of4":{k:round(float(np.mean([h[k] for h in nov_hits])),3) for k in nov_hits[0]}}
        print(t,json.dumps(res["targets"][t]),flush=True)
        json.dump(res,open(os.path.join(DER,os.environ.get("R2_PCOUT","r2_positive_control.json")),"w"),indent=1)
