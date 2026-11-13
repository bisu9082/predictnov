import numpy as np, pandas as pd, json, warnings
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut
from scipy import stats
warnings.filterwarnings("ignore")
rng_global=np.random.RandomState(12345)

import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived")                       # redistributed derived data
RAWP=os.path.join(ROOT,"data","processed","integrated_17compounds.csv")   # access-controlled, not redistributed
STRUCT=os.path.join(ROOT,"data","processed","structures.json") # agent-tag -> SMILES, built from the PubChem CIDs in SI Table S1; not redistributed
SM=json.load(open(STRUCT))
F=np.load(os.path.join(DER,"feats.npz"),allow_pickle=True)
AG=list(F["agents"]); ECFP=F["ecfp"].astype(float); CB=F["chemberta"]
NOV=["A-230","A-232","A-234","A-242"]
FAM={**{a:"G-series" for a in ["DMMP","GA","GB","GD","GF","VX"]},
     **{a:"blister/blood" for a in ["AC","CG","CK","HD","HN","L","PS"]},
     **{a:"Novichok" for a in NOV}}
df=pd.read_csv(RAWP)
df=df[df["Concentration"]>0].reset_index(drop=True)
ycols=[c for c in df.columns if c.startswith("Dye")]
Y=df[ycols].values.astype(float)
SA=df["Agent"].values; SC=df["Concentration"].values.astype(float)
Nc=[i for i,c in enumerate(ycols) if c.endswith("_N")]; Uc=[i for i,c in enumerate(ycols) if c.endswith("_U")]

RD_NAMES=["MolWt","MolLogP","TPSA","NumHAcceptors","NumHDonors","NumRotatableBonds",
          "NumAromaticRings","FractionCSP3","NumHeteroatoms","RingCount","NHOHCount","NOCount"]
RD=np.vstack([[getattr(Descriptors,n)(Chem.MolFromSmiles(SM[a])) for n in RD_NAMES] for a in AG])
dft=pd.read_csv(os.path.join(DER,"dft_results.csv")).set_index("tag")
DN=["homo_ev","lumo_ev","mu_ev","eta_ev","omega_ev","softness"]
DFT=np.array([dft.loc[a,DN].astype(float).values if a in dft.index else [np.nan]*len(DN) for a in AG])
REPS={"RDKit":RD,"DFT":DFT,"ECFP":ECFP,"ChemBERTa":CB,"Combined":np.hstack([RD,DFT,CB])}
PCA_K={"RDKit":None,"DFT":None,"ECFP":10,"ChemBERTa":10,"Combined":12}
aidx={a:i for i,a in enumerate(AG)}

def build_X(rep,pca_k,fit_mask):
    R=REPS[rep].copy()
    if np.isnan(R).any():
        cm=np.nanmean(R[fit_mask],axis=0); ii=np.where(np.isnan(R)); R[ii]=np.take(cm,ii[1])
    R=StandardScaler().fit(R[fit_mask]).transform(R)
    if pca_k:
        k=min(pca_k, int(fit_mask.sum())-1, R.shape[1]-1)
        if k>=2 and R.shape[1]>k: R=PCA(n_components=k).fit(R[fit_mask]).transform(R)
    Xs=np.vstack([R[aidx[a]] for a in SA])
    conc=np.log10(SC).reshape(-1,1)
    tr_ag=np.isin(SA,np.array(AG)[fit_mask])
    conc=StandardScaler().fit(conc[tr_ag]).transform(conc)
    return np.hstack([Xs,conc])
def gp(seed):
    k=C(1.0,(1e-2,1e2))*RBF(1.0,(1e-1,1e2))+WhiteKernel(1.0,(1e-3,1e1))
    return GaussianProcessRegressor(kernel=k,normalize_y=True,alpha=1e-6,n_restarts_optimizer=3,random_state=seed)
def run(rep,train,test,seed):
    fm=np.array([a in train for a in AG])
    X=build_X(rep,PCA_K[rep],fm)
    tr=np.isin(SA,list(train)); te=np.isin(SA,list(test))
    ys=StandardScaler().fit(Y[tr]); g=gp(seed).fit(X[tr],ys.transform(Y[tr]))
    mu,std=g.predict(X[te],return_std=True); Yh=ys.inverse_transform(mu)
    rows=[]
    for i,(a,c) in enumerate(zip(SA[te],SC[te])):
        yt,yp=Y[te][i],Yh[i]
        rows.append(dict(rep=rep,agent=a,family=FAM[a],conc=c,seed=seed,
            rmse=float(np.sqrt(np.mean((yt-yp)**2))),
            cosine=float(np.dot(yt,yp)/(np.linalg.norm(yt)*np.linalg.norm(yp)+1e-9)),
            cos_N=float(np.dot(yt[Nc],yp[Nc])/(np.linalg.norm(yt[Nc])*np.linalg.norm(yp[Nc])+1e-9)),
            cos_U=float(np.dot(yt[Uc],yp[Uc])/(np.linalg.norm(yt[Uc])*np.linalg.norm(yp[Uc])+1e-9)),
            pred_sum=float(yp.sum()),unc=float(np.mean(std[i]))))
    return pd.DataFrame(rows),Yh
def mbase(train,test):
    tr=np.isin(SA,list(train)); te=np.isin(SA,list(test)); yb=Y[tr].mean(0)
    return pd.DataFrame([dict(rep="MeanBase",agent=a,family=FAM[a],conc=c,seed=0,
        rmse=float(np.sqrt(np.mean((Y[te][i]-yb)**2))),
        cosine=float(np.dot(Y[te][i],yb)/(np.linalg.norm(Y[te][i])*np.linalg.norm(yb)+1e-9)))
        for i,(a,c) in enumerate(zip(SA[te],SC[te]))])

SEEDS=[0,1,2,3,4]; nonov=[a for a in AG if a not in NOV]; allrep=list(REPS)
raw=[]
# LNFO
for rep in allrep:
    for s in SEEDS:
        d,_=run(rep,set(nonov),set(NOV),s); d["regime"]="LNFO"; raw.append(d)
raw.append(mbase(set(nonov),set(NOV)).assign(regime="LNFO"))
# LOAO (all 17)
for rep in allrep:
    for a in AG:
        d,_=run(rep,set(x for x in AG if x!=a),{a},0); d["regime"]="LOAO"; raw.append(d)
for a in AG:
    raw.append(mbase(set(x for x in AG if x!=a),{a}).assign(regime="LOAO"))
# family-LOFO
for fam in ["G-series","blister/blood","Novichok"]:
    tst=[a for a in AG if FAM[a]==fam]; trn=[a for a in AG if FAM[a]!=fam]
    for rep in allrep:
        d,_=run(rep,set(trn),set(tst),0); d["regime"]=f"LOFO:{fam}"; raw.append(d)
    raw.append(mbase(set(trn),set(tst)).assign(regime=f"LOFO:{fam}"))
R=pd.concat(raw,ignore_index=True); R.to_csv(os.path.join(DER,"raw_results.csv"),index=False)

def agg(regime,rep):
    x=R[(R.regime==regime)&(R.rep==rep)]
    return x.rmse.mean(),x.rmse.std(),x.cosine.mean()
print("=== LNFO (headline): train 13 non-Novichok -> predict 4 A-series ===")
lnfo={}
for rep in allrep+["MeanBase"]:
    m,sd,cs=agg("LNFO",rep); lnfo[rep]=m
    print(f"  {rep:10} RMSE {m:5.3f}±{sd:4.2f}  cos {cs:5.3f}")
print("=== LOAO (within accessible space) best reps ===")
for rep in ["RDKit","DFT","ChemBERTa","MeanBase"]:
    m,sd,cs=agg("LOAO",rep); print(f"  {rep:10} RMSE {m:5.3f}  cos {cs:5.3f}")

# best transfer rep = lowest LNFO rmse among molecular reps
best=min(["RDKit","DFT","ECFP","ChemBERTa","Combined"],key=lambda r:lnfo[r])
print(f"\nBest representation (LNFO): {best}  (RMSE {lnfo[best]:.3f} vs MeanBase {lnfo['MeanBase']:.3f})")

# per-agent LNFO for best rep + mean baseline
pa=R[(R.regime=="LNFO")&(R.rep==best)].groupby("agent").rmse.mean()
pab=R[(R.regime=="LNFO")&(R.rep=="MeanBase")].groupby("agent").rmse.mean()
print("per-agent LNFO RMSE (best vs meanbase):")
for a in NOV: print(f"  {a}: {pa[a]:.2f}  (base {pab[a]:.2f})")

# ---- STATS: best rep vs mean baseline on LNFO per-sample rmse ----
bs=R[(R.regime=="LNFO")&(R.rep==best)&(R.seed==0)].sort_values(["agent","conc"]).rmse.values
mb=R[(R.regime=="LNFO")&(R.rep=="MeanBase")].sort_values(["agent","conc"]).rmse.values
diff=mb-bs  # positive = best better
W,psh=stats.shapiro(diff)
if psh>0.05: tstat,pv=stats.ttest_rel(mb,bs); test="paired t-test"
else: tstat,pv=stats.wilcoxon(mb,bs); test="Wilcoxon"
d_cohen=np.mean(diff)/(np.std(diff,ddof=1)+1e-9)
# bootstrap 95% CI of mean diff
boot=np.array([np.mean(rng_global.choice(diff,len(diff),replace=True)) for _ in range(2000)])
ci=(float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5)))
print(f"\n=== STATS ({best} vs MeanBase, LNFO) ===")
print(f"Shapiro p={psh:.3f} -> {test}; stat={tstat:.3f} p={pv:.4f}; Cohen d={d_cohen:.3f}; 95%CI mean ΔRMSE={ci}")

# ---- SANITY ----
# 1 monotonicity: predicted sum ΔE increases with conc (LNFO best, seed0)
mono=[]
sub=R[(R.regime=="LNFO")&(R.rep==best)&(R.seed==0)]
for a in NOV:
    s=sub[sub.agent==a].sort_values("conc")
    rho=stats.spearmanr(s.conc,s.pred_sum).correlation; mono.append(rho)
mono_pass=np.mean([m>0 for m in mono])
# also measured monotonicity
meas_mono=[]
for a in NOV:
    idx=np.where(SA==a)[0]; oc=np.argsort(SC[idx]); tot=Y[idx][oc].sum(1)
    meas_mono.append(stats.spearmanr(SC[idx][oc],tot).correlation)
# 2 baseline plausibility: mean baseline R2 on LNFO ~ <=0
te=np.isin(SA,NOV); yb=Y[~te].mean(0)
r2_base=1-np.sum((Y[te]-yb)**2)/np.sum((Y[te]-Y[te].mean(0))**2)
rand_cls=1/17
# 3 cross-condition consistency: corr of cos_N and cos_U across held-out (best,LNFO)
cc=stats.pearsonr(sub.cos_N,sub.cos_U).statistic
print(f"\n=== SANITY ===")
print(f"1 monotonicity: predicted {np.mean([m>0 for m in mono])*100:.0f}% agents ↑ (rho={[round(x,2) for x in mono]}); measured rho={[round(x,2) for x in meas_mono]}")
print(f"2 baseline plausibility: meanbase LNFO R2={r2_base:.3f} (≤0 기대); classifier random={rand_cls:.3f}")
print(f"3 cross-condition: corr(cos_N,cos_U)={cc:.3f}")

# ---- DOWNSTREAM sensing payoff: RF on measured 68; classify predicted A-series (hazard family) ----
clf=RandomForestClassifier(300,random_state=0).fit(Y,[FAM[a] for a in SA])
_,Yh_best=run(best,set(nonov),set(NOV),0)
pred_fam=clf.predict(Yh_best); true_fam=[FAM[a] for a in SA[np.isin(SA,NOV)]]
fam_acc=np.mean([p==t for p,t in zip(pred_fam,true_fam)])
# per-agent identity
clf2=RandomForestClassifier(300,random_state=0).fit(Y,SA)
id_acc=np.mean(clf2.predict(Yh_best)==SA[np.isin(SA,NOV)])
print(f"\n=== SENSING PAYOFF (predicted A-series fingerprints) ===")
print(f"hazard-family top-1 acc (predicted→Novichok class): {fam_acc:.3f}")
print(f"agent-identity top-1 acc: {id_acc:.3f}")

summary=dict(
 regime="LNFO_headline", best_representation=best,
 lnfo_rmse={k:round(float(v),3) for k,v in lnfo.items()},
 lnfo_per_agent_best={a:round(float(pa[a]),3) for a in NOV},
 lnfo_per_agent_meanbase={a:round(float(pab[a]),3) for a in NOV},
 stat_test=test, p_value=round(float(pv),4), cohens_d=round(float(d_cohen),3),
 ci95_mean_delta_rmse=[round(ci[0],3),round(ci[1],3)],
 sanity=dict(monotonicity_pass_frac=float(np.mean([m>0 for m in mono])),
             meanbase_R2=round(float(r2_base),3), classifier_random=round(rand_cls,3),
             cross_condition_corr=round(float(cc),3)),
 sensing_payoff=dict(hazard_family_acc=round(float(fam_acc),3), agent_identity_acc=round(float(id_acc),3)),
 seeds=SEEDS, bootstrap=2000, n_train_molecules=13, n_test_molecules=4, n_samples=int(len(df)))
json.dump(summary,open(os.path.join(DER,"experiment_summary.json"),"w"),indent=1,ensure_ascii=False)
print("\nsaved raw_results.csv + experiment_summary.json")

# ---- SUPPLEMENTAL: what do predicted A-series classify AS? nerve-triage ----
print("\n=== SUPP: predicted A-series family assignments ===")
from collections import Counter
print("assigned families:", dict(Counter(pred_fam)))
NERVE={"G-series","Novichok"}
tri_true=["nerve"]*len(true_fam)
tri_pred=["nerve" if p in NERVE else "non-nerve" for p in pred_fam]
tri_acc=np.mean([p==t for p,t in zip(tri_pred,tri_true)])
print(f"nerve-vs-nonnerve triage acc (predicted A-series): {tri_acc:.3f}")
# measured A-series baseline triage (upper bound)
meas_tri=np.mean([FAM[a] in NERVE for a in SA[np.isin(SA,NOV)]])
print(f"(measured A-series are all nerve-class by definition: {meas_tri:.3f})")
supp=dict(predicted_family_counts=dict(Counter(pred_fam)), nerve_triage_acc=round(float(tri_acc),3))
js=json.load(open(os.path.join(DER,"experiment_summary.json")))
js["sensing_payoff"]["nerve_triage_acc"]=round(float(tri_acc),3)
js["sensing_payoff"]["predicted_family_counts"]=dict(Counter([str(x) for x in pred_fam]))
json.dump(js,open(os.path.join(DER,"experiment_summary.json"),"w"),indent=1,ensure_ascii=False)
print("updated experiment_summary.json")
