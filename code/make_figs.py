import numpy as np, pandas as pd, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
matplotlib.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
  'legend.frameon':False,'savefig.dpi':300,
  'axes.prop_cycle':matplotlib.cycler('color',['#E69F00','#56B4E9','#009E73','#0072B2','#D55E00','#CC79A7'])})
R=pd.read_csv("/tmp/predictnov/raw_results.csv"); S=json.load(open("/tmp/predictnov/experiment_summary.json"))
NOV=["A-230","A-232","A-234","A-242"]; best=S["best_representation"]
def A(regime,rep,col="rmse"): 
    x=R[(R.regime==regime)&(R.rep==rep)]; return x[col].mean(),x[col].std()

# ---------- Fig 1: representation comparison + extrapolation gap ----------
fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))
reps=["RDKit","DFT","ECFP","ChemBERTa","Combined"]
mns=[A("LNFO",r)[0] for r in reps]; base=A("LNFO","MeanBase")[0]
bars=ax[0].bar(range(len(reps)),mns,color=['#009E73','#009E73','#56B4E9','#56B4E9','#56B4E9'])
ax[0].axhline(base,ls='--',c='#555555',lw=1); ax[0].text(4.4,base+0.03,'mean baseline',ha='right',va='bottom',fontsize=6,color='#555555')
ax[0].set_xticks(range(len(reps))); ax[0].set_xticklabels(reps,rotation=30,ha='right')
ax[0].set_ylabel(r'LNFO mean RMSE ($\Delta E$)'); ax[0].set_ylim(5.8,6.9)
ax[0].set_title('(a) Which representation transfers?',loc='left',fontweight='bold',fontsize=8)
# panel b: LOAO vs LNFO for physics reps
x=np.arange(2); w=0.35
loao=[A("LOAO","RDKit")[0],A("LOAO","DFT")[0]]; lnfo=[A("LNFO","RDKit")[0],A("LNFO","DFT")[0]]
ax[1].bar(x-w/2,loao,w,label='LOAO (within accessible)',color='#0072B2')
ax[1].bar(x+w/2,lnfo,w,label='LNFO (extrapolate to Novichok)',color='#D55E00')
ax[1].set_xticks(x); ax[1].set_xticklabels(['RDKit','DFT']); ax[1].set_ylabel(r'mean RMSE ($\Delta E$)')
ax[1].legend(fontsize=6,loc='upper left'); ax[1].set_title('(b) Extrapolation gap',loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(); plt.savefig("/tmp/predictnov/Fig1_representation.png",bbox_inches='tight'); plt.close()

# ---------- Fig 2: per-agent difficulty gradient (headline) ----------
fig,ax=plt.subplots(figsize=(3.6,2.9))
pa=[S["lnfo_per_agent_best"][a] for a in NOV]; pb=[S["lnfo_per_agent_meanbase"][a] for a in NOV]
x=np.arange(4); w=0.38
ax.bar(x-w/2,pa,w,label=f'{best}-GP (transfer)',color='#009E73')
ax.bar(x+w/2,pb,w,label='mean baseline',color='#999999')
ax.set_xticks(x); ax.set_xticklabels(NOV)
ax.annotate('amidine\n(closer to known)',xy=(0,pa[0]),xytext=(0.1,7.2),fontsize=6,ha='left',
            arrowprops=dict(arrowstyle='->',lw=0.6,color='#333'))
ax.annotate('guanidine\n(divergent → unpredictable)',xy=(3,pa[3]),xytext=(1.2,9.8),fontsize=6,ha='left',
            arrowprops=dict(arrowstyle='->',lw=0.6,color='#333'))
ax.set_ylabel(r'LNFO RMSE ($\Delta E$)'); ax.legend(fontsize=6,loc='upper left')
ax.set_title('(a) Prediction difficulty tracks chemical divergence',loc='left',fontweight='bold',fontsize=7.5)
plt.tight_layout(); plt.savefig("/tmp/predictnov/Fig2_peragent.png",bbox_inches='tight'); plt.close()

# ---------- Fig 3: sanity monotonicity + sensing failure ----------
fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))
# (a) measured vs predicted total ΔE across concentration for A-series (monotonicity)
sub=R[(R.regime=="LNFO")&(R.rep==best)&(R.seed==0)]
DATA="/mnt/user-data/uploads/## research/deltaE"
raw=pd.read_csv(f"{DATA}/data/processed/integrated_17compounds.csv"); raw=raw[raw.Concentration>0]
yc=[c for c in raw.columns if c.startswith("Dye")]
for a in NOV:
    s=sub[sub.agent==a].sort_values("conc")
    ax[0].plot(s.conc,s.pred_sum,'-o',ms=3,lw=1,label=a)
ax[0].set_xscale('log'); ax[0].set_xlabel(r'concentration ($\mu$M)'); ax[0].set_ylabel(r'predicted $\Sigma\Delta E$')
ax[0].legend(fontsize=6,ncol=2); ax[0].set_title('(a) Predictions are concentration-monotonic',loc='left',fontweight='bold',fontsize=7.5)
# (b) downstream classification of predicted A-series
cnt=S["sensing_payoff"]["predicted_family_counts"]
labs=list(cnt.keys()); vals=[cnt[k] for k in labs]
ax[1].bar(range(len(labs)),vals,color=['#D55E00','#0072B2','#009E73'][:len(labs)])
ax[1].set_xticks(range(len(labs))); ax[1].set_xticklabels(labs,rotation=15,ha='right',fontsize=6)
ax[1].set_ylabel('predicted A-series count (of 16)')
ax[1].set_title('(b) Predicted fingerprints lose Novichok identity',loc='left',fontweight='bold',fontsize=7)
ax[1].text(0.5,0.9,'0/16 → Novichok\n3/16 → nerve-class',transform=ax[1].transAxes,fontsize=6,va='top')
plt.tight_layout(); plt.savefig("/tmp/predictnov/Fig3_sensing.png",bbox_inches='tight'); plt.close()
print("figures saved")

# ---------- results_table.tex ----------
rows="\n".join(f"{r} & {A('LNFO',r)[0]:.2f} & {A('LNFO',r,'cosine')[0]:.3f} & {A('LOAO',r)[0]:.2f} \\\\"
               for r in reps)
tex=r"""\begin{table}[t]\centering
\caption{Transfer prediction of 58-channel colorimetric fingerprints. LNFO = Leave-Novichok-Family-Out (train on 13 accessible agents, predict 4 authentic Novichok); LOAO = Leave-One-Agent-Out. RMSE in $\Delta E$ units (lower better).}
\label{tab:main}
\begin{tabular}{lccc}
\hline
Representation & LNFO RMSE & LNFO cos & LOAO RMSE \\
\hline
"""+rows+r"""
\hline
Mean baseline & """+f"{A('LNFO','MeanBase')[0]:.2f} & {A('LNFO','MeanBase','cosine')[0]:.3f} & {A('LOAO','MeanBase')[0]:.2f}"+r""" \\
\hline
\end{tabular}
\par\smallskip\footnotesize Best (DFT) vs mean baseline: paired t, $p="""+f"{S['p_value']}"+r"$, Cohen's $d="+f"{S['cohens_d']}"+r"$, 95\% CI $\Delta$RMSE $"+f"{S['ci95_mean_delta_rmse']}"+r"$."+r"""
\end{table}"""
open("/tmp/predictnov/results_table.tex","w").write(tex)
print("results_table.tex saved"); print(tex[:200])
