import numpy as np, pandas as pd, json, os
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
os.environ["TOKENIZERS_PARALLELISM"]="false"

# Structures are not embedded in this public repository. Build data/processed/structures.json
# ({"DMMP": "<SMILES>", ...}, same 17 tags and order as SI Table S1) from the PubChem CIDs listed
# in SI Table S1; the file is treated like the raw matrix and is not redistributed.
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived")                       # redistributed derived data
RAWP=os.path.join(ROOT,"data","processed","integrated_17compounds.csv")   # access-controlled, not redistributed
STRUCT=os.path.join(ROOT,"data","processed","structures.json") # agent-tag -> SMILES, built from the PubChem CIDs in SI Table S1; not redistributed
SMILES = json.load(open(STRUCT))
DESC=os.path.join(ROOT,"data","processed","agent_descriptors.csv")   # optional measured-reference MW table
desc=pd.read_csv(DESC).set_index("Name") if os.path.exists(DESC) else None

print("=== SMILES → RDKit MW vs 실측 desc MW (무결성 대조) ===")
ok=0
for a,smi in SMILES.items():
    m=Chem.MolFromSmiles(smi)
    if m is None: print(f"  {a}: PARSE FAIL"); continue
    mw=Descriptors.MolWt(m)
    if desc is None: print(f"  {a:6} RDKit {mw:7.2f}"); ok+=1; continue
    ref=desc.loc[a,"MW"]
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

np.savez(os.path.join(DER,"feats.npz"), agents=np.array(agents),
         ecfp=ecfp, chemberta=chemberta)
print("saved data/derived/feats.npz (run code/molformer.py next to add the MolFormer embedding)")
