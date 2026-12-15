"""Learn ordered language roles and ground each through the local WAM."""
import argparse,base64,json,sys,itertools,hashlib
import numpy as np
import torch
from torch import nn
from axiom.data import tokens,encode
from axiom.train import save_atomic
from .audit import P
from .service import Policy

COLORS=("red","blue","green","yellow")
FORMS=("stack the {} on the {}","put the {} on top of the {}",
       "place the {} onto the {}","pick up the {} and put it on the {}",
       "use the {1} as the base for the {0}","on top of the {1} place the {0}",
       "the {1} goes under the {0}","put the {1} underneath the {0}")
HELD=("place the {} on top of the {}","on top of the {1} put the {0}",
      "stack the {} onto the {}","pick up the {} and place it on the {}")
OUT=P/"models/stack"


class Roles(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.words=nn.Embedding(n,48,padding_idx=0)
        self.seq=nn.GRU(48,64,batch_first=True,bidirectional=True)
        self.head=nn.Linear(128,2)

    def forward(self,x):
        return self.head(self.seq(self.words(x))[0]).transpose(1,2).masked_fill(x[:,None]==0,-1e4)


def examples(forms):
    for a,b in itertools.permutations(COLORS,2):
        for form in forms:
            for x,y in itertools.product(("block","cube"),repeat=2):
                phrase=form.format(a+" "+x,b+" "+y)
                yield phrase,[tokens(phrase).index(c) for c in (a,b)],{a,b}=={"red","blue"}


def train():
    torch.manual_seed(204)
    OUT.mkdir(exist_ok=True)
    rows=list(examples(FORMS))
    vocab={w:i+2 for i,w in enumerate(sorted({w for s,_,held in rows if not held for w in tokens(s)}))}
    net=Roles(len(vocab)+2).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.006)
    def batch(data):
        return torch.tensor(np.stack([encode(s,vocab) for s,_,_ in data]),device="cuda"),torch.tensor([y for _,y,_ in data],device="cuda")
    data=[r for r in rows if not r[2]]
    x,y=batch(data)
    for _ in range(35):
        for ids in torch.randperm(len(x),device="cuda").split(64):
            loss=nn.functional.cross_entropy(net(x[ids]).flatten(0,1),y[ids].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    metrics={}
    for key,group in (("train",data),("held_pair",[r for r in rows if r[2]]),("held_forms",list(examples(HELD)))):
        x,y=batch(group)
        metrics[key]=[int((net(x).argmax(-1)==y).all(1).sum()),len(y)]
    print(metrics)
    snap=torch.load(P/"models/local/wam.pt",map_location="cpu",weights_only=True)
    snap.update(role_weights=net.state_dict(),role_vocab=vocab,role_metrics=metrics)
    save_atomic(OUT/"stack.pt",snap)
    (OUT/"language.json").write_text(json.dumps(metrics,indent=2))


def resolve(net,vocab,s):
    words=tokens(s)
    if len(words)>24 or any(w not in vocab for w in words) or sum(w in COLORS for w in words)!=2:
        return None
    prob=net(torch.tensor(encode(s,vocab),device="cuda")[None]).softmax(-1)[0]
    roles=[words[i] for i in prob.argmax(1).tolist()]
    if len(set(roles))<2 or any(c not in COLORS for c in roles) or prob.max(1).values.min()<.8:
        return None
    return roles


@torch.inference_mode()
def serve():
    path=(P/"models/shift" if "--shift" in sys.argv else OUT)/"stack.pt"
    p=Policy(path)
    snap=torch.load(path,map_location="cpu",weights_only=True)
    vocab=snap["role_vocab"]
    net=Roles(len(vocab)+2).cuda()
    net.load_state_dict(snap["role_weights"])
    print(json.dumps(dict(ready=True,seeds=p.seeds,sha256=hashlib.sha256(path.read_bytes()).hexdigest())),flush=True)
    for line in sys.stdin:
        req=json.loads(line)
        roles=resolve(net,vocab,req["instruction"])
        goals=[]
        if roles:
            rgb=np.frombuffer(base64.b64decode(req["rgb"]),np.uint8).reshape(req["shape"])
            for c in roles:
                pred=p.step(rgb,req["pose"],req["joints"],f"Pick up the {c} block",False)
                goals.append(pred["remembered_target"])
        print(json.dumps(dict(roles=roles,goals=goals),allow_nan=False),flush=True)


if __name__=="__main__":
    serve() if "--serve" in sys.argv else train()
