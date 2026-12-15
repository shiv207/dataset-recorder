"""Aligned transition tensors. Supervision and inference inputs stay separate."""
import hashlib,json
import numpy as np
import torch
from axiom.data import encode,tokens
from .audit import P

H=8


def manifest():
    data=(P/"manifest.json").read_bytes()
    rows=json.loads(data)
    words=sorted({w for r in rows if r["split"]=="train" for w in tokens(r["text"])})
    return rows,{word:i+2 for i,word in enumerate(words)},hashlib.sha256(data).hexdigest()


class Bank:
    def __init__(self,entries,vocab,device="cuda"):
        self.entries=entries
        self.items=[]
        for e in entries:
            with np.load(P/"cache"/e["file"]) as f:
                x={k:f[k] for k in f.files if k!="rgb"}
                rgb=f["rgb"]
            n=len(rgb)
            # A fixed visual anchor prevents a constant learned target from gaming world loss.
            x["visual"]=rgb.reshape(n,8,12,8,12,3).mean((2,4),dtype=np.float32).reshape(n,-1)/255
            x["initial"]=rgb[0].transpose(2,0,1).copy()
            x["text"]=encode(e["text"],vocab)
            x["goal"]=np.array(e["goal"] or [0,0,0],np.float32)
            x["success"]=np.float32(-1 if e["success"] is None else e["success"])
            x["real"]=np.bool_(e["real"])
            x["previous"]=np.vstack([np.zeros((1,5),np.float32),x["actions"][:-1]])
            good=x["good"]
            x["starts"]=np.flatnonzero(good)
            x["valid"]=np.r_[good,False]
            x["mistake"]=x.get("mistake",np.zeros(n,bool))
            x["fresh"]=x.get("fresh",np.ones(n,bool))
            if len(x["starts"]):
                self.items.append(x)
        # Pack frames once and sample on the GPU without padding complete episodes.
        self.fixed={}
        self.frames={}
        for key in ("initial","text","goal","success","real"):
            self.fixed[key]=torch.as_tensor(np.stack([x[key] for x in self.items]),device=device)
        for key in ("states","poses","previous","actions","valid","visual","attached","mistake","recovery","fresh"):
            self.frames[key]=torch.as_tensor(np.concatenate([x[key] for x in self.items]),device=device)
        self.offset=np.cumsum([0]+[len(x["poses"]) for x in self.items])
        self.lengths=np.diff(self.offset)
        self.count=len(self.items)
        self.items=[x["starts"] for x in self.items]
        self.device=device

    def batches(self,seed,group=16,steps=16,full=True):
        rng=np.random.default_rng(seed)
        ids=rng.permutation(self.count)
        if full:
            windows=[(i,s) for i in ids for s in np.array_split(rng.permutation(self.items[i]),
                     max(1,int(np.ceil(len(self.items[i])/steps))))]
            rng.shuffle(windows)
        else:
            windows=[(i,rng.choice(self.items[i],steps)) for i in ids]
        for start in range(0,len(windows),group):
            pack=windows[start:start+group]
            ep=np.array([i for i,_ in pack])
            owner=np.repeat(np.arange(len(ep)),[len(s) for _,s in pack])
            t=np.concatenate([s for _,s in pack])
            def tensor(x):
                return torch.as_tensor(x,device=self.device)
            orig=self.offset[ep]
            idx=t+orig[owner]
            future=tensor(np.minimum(idx[:,None]+np.arange(H+1),self.offset[ep[owner]+1,None]-1))
            b={k:v[tensor(ep)] for k,v in self.fixed.items()}
            b["owner"]=tensor(owner)
            b["t"]=tensor(t)
            b["home"]=self.frames["poses"][tensor(orig)]
            for k,v in self.frames.items():
                b[k]=v[future]
            b["mask"]=b["valid"][:,:-1].int().cumprod(1).bool()
            yield b
