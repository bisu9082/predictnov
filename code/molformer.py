import numpy as np, json, os, warnings
warnings.filterwarnings("ignore"); os.environ["TOKENIZERS_PARALLELISM"]="false"
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
DER=os.path.join(ROOT,"data","derived")                       # redistributed derived data
RAWP=os.path.join(ROOT,"data","processed","integrated_17compounds.csv")   # access-controlled, not redistributed
STRUCT=os.path.join(ROOT,"data","processed","structures.json") # agent-tag -> SMILES, built from the PubChem CIDs in SI Table S1; not redistributed
SM=json.load(open(STRUCT)); agents=list(SM.keys())
import torch
from transformers import AutoModel, AutoTokenizer
name="ibm/MoLFormer-XL-both-10pct"
try:
    tok=AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    mdl=AutoModel.from_pretrained(name, deterministic_eval=True, trust_remote_code=True); mdl.eval()
    embs=[]
    with torch.no_grad():
        for a in agents:
            enc=tok(SM[a], return_tensors="pt", padding=True)
            out=mdl(**enc)
            # pooler_output or mean of last_hidden_state
            v=getattr(out,"pooler_output",None)
            if v is None: v=out.last_hidden_state.mean(1)
            embs.append(v[0].numpy())
    molformer=np.vstack(embs)
    print("MolFormer OK shape", molformer.shape)
    F=dict(np.load(os.path.join(DER,"feats.npz"),allow_pickle=True))
    F["molformer"]=molformer
    np.savez(os.path.join(DER,"feats.npz"), **F)
    print("saved molformer into feats.npz; keys:", list(F.keys()))
except Exception as e:
    print("MOLFORMER FAILED:", repr(e))
