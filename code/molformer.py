import numpy as np, json, os, warnings
warnings.filterwarnings("ignore"); os.environ["TOKENIZERS_PARALLELISM"]="false"
SM=json.load(open("smiles.json")); agents=list(SM.keys())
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
    F=dict(np.load("feats.npz",allow_pickle=True))
    F["molformer"]=molformer
    np.savez("feats.npz", **F)
    print("saved molformer into feats.npz; keys:", list(F.keys()))
except Exception as e:
    print("MOLFORMER FAILED:", repr(e))
