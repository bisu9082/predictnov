import numpy as np, pandas as pd, json, os
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
os.environ["TOKENIZERS_PARALLELISM"]="false"

SMILES = {
 "DMMP":"COP(C)(=O)OC","GA":"CCOP(=O)(C#N)N(C)C","GB":"CC(C)OP(C)(=O)F",
 "GD":"CC(C)(C)C(C)OP(C)(=O)F","GF":"O=P(C)(F)OC1CCCCC1","VX":"CCOP(C)(=O)SCCN(C(C)C)C(C)C",
 "AC":"C#N","CG":"O=C(Cl)Cl","CK":"ClC#N","HD":"ClCCSCCCl","HN":"ClCCN(CCCl)CCCl",
 "L":"Cl/C=C/[As](Cl)Cl","PS":"[O-][N+](=O)C(Cl)(Cl)Cl",
 "A-230":"CP(=O)(F)/N=C(/C)N(CC)CC","A-232":"FP(=O)(OC)/N=C(/C)N(CC)CC",
 "A-234":"FP(=O)(OCC)/N=C(/C)N(CC)CC","A-242":"CP(=O)(F)N=C(N(CC)CC)N(CC)CC",
}
DATA="/mnt/user-data/uploads/## research/deltaE"
desc=pd.read_csv(f"{DATA}/data/results/agent_descriptors.csv").set_index("Name")

print("=== SMILES → RDKit MW vs 실측 desc MW (무결성 대조) ===")
ok=0
for a,smi in SMILES.items():
    m=Chem.MolFromSmiles(smi)
    if m is None: print(f"  {a}: PARSE FAIL"); continue
    mw=Descriptors.MolWt(m); ref=desc.loc[a,"MW"]
    flag="✅" if abs(mw-ref)<1.0 else "⚠️"
    if abs(mw-ref)<1.0: ok+=1
    print(f"  {a:6} RDKit {mw:7.2f} | desc {ref:7.2f} {flag}")
print(f"MW 일치 {ok}/{len(SMILES)}")

# Morgan ECFP (structural, non-pretrained control)
def morgan(smi,nb=1024):
    m=Chem.MolFromSmiles(smi)
    fp=AllChem.GetMorganFingerprintAsBitVect(m,2,nBits=nb)
    arr=np.zeros((nb,),dtype=np.int8); AllChem.DataStructs.ConvertToNumpyArray(fp,arr); return arr
agents=list(SMILES.keys())
ecfp=np.vstack([morgan(SMILES[a]) for a in agents])
print("ECFP shape",ecfp.shape)

# ChemBERTa pretrained embedding (transfer)
print("=== ChemBERTa 임베딩 로드 ===")
import torch
from transformers import AutoTokenizer, AutoModel
name="DeepChem/ChemBERTa-77M-MLM"
tok=AutoTokenizer.from_pretrained(name)
mdl=AutoModel.from_pretrained(name); mdl.eval()
embs=[]
with torch.no_grad():
    for a in agents:
        enc=tok(SMILES[a],return_tensors="pt")
        out=mdl(**enc).last_hidden_state[0]      # (L,H)
        embs.append(out.mean(0).numpy())          # mean-pool
chemberta=np.vstack(embs)
print("ChemBERTa shape",chemberta.shape)

np.savez("/tmp/predictnov/feats.npz", agents=np.array(agents),
         ecfp=ecfp, chemberta=chemberta)
json.dump(SMILES, open("/tmp/predictnov/smiles.json","w"), indent=1)
print("saved feats.npz + smiles.json")
