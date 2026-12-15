"""Tune WAM visual grounding and height. Evaluate untouched Isaac layouts."""
import json,cv2,torch,numpy as np
from torch.nn import functional as F
from axiom.data import encode
from axiom.train import save_atomic
from axiom.workspace import CAMERA_X,CAMERA_Z,TABLE_Z,APERTURE_TO_FOCAL
from .model import unproject
from .service import Policy
from .train import ground_loss
from .audit import P

src=P/"models/stack/stack.pt"
out=P/"models/shift"
out.mkdir(exist_ok=True)
torch.manual_seed(512)
policy=Policy(src)
m=policy.net
seen=set(policy.seeds)
def load(domain,n):
    rows=[]
    paths=sorted((P/"episodes/shift"/domain).glob("*.npz"))
    assert len(paths)==n
    for path in paths:
        seed=int(path.stem)
        assert seed not in seen
        seen.add(seed)
        with np.load(path) as d:
            if not d["rgb"].size:
                continue
            image=cv2.resize(d["rgb"],(96,96),interpolation=cv2.INTER_AREA)
            for c,(x,y,h) in zip(d["colors"],d["targets"]):
                span=(CAMERA_Z-TABLE_Z-h)*APERTURE_TO_FOCAL*.5
                rows.append((image.transpose(2,0,1),encode(f"Pick up the {c} block",policy.vocab),
                    [(x-CAMERA_X)/span,-y/span,(h-.038)/.01]))
    return tuple(torch.tensor(np.stack(a),device="cuda") for a in zip(*rows))

@torch.no_grad()
def score(net,data,n):
    x,t,y=data
    g=torch.cat([net.perceive(a,b)[0] for a,b in zip(x.split(32),t.split(32))])
    err=(unproject(g)-unproject(y.float()))*1000
    xy=err[:,:2].norm(dim=1)
    z=err[:,2].abs()
    return dict(requests=n*3,uncalibrated=n-len(x)//3,within=int(((xy<6)&(z<3)).sum()),
                xy_mm=float(xy.mean()),height_mm=float(z.mean()))

train=load("train",120)
val=load("validation",30)
snap=torch.load(src,map_location="cpu",weights_only=True)
snap["seen_simulation_seeds"]=sorted(seen)
m.requires_grad_(False)
for module in [m.ground,m.height,m.spatial]:
    module.requires_grad_(True)
opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.00022)
best=(-1,-1000)
x,t,y=train
print("before",score(m,train,120),score(m,val,30))
for epoch in range(16):
    for ix in torch.randperm(len(x),device="cuda").split(24):
        im=(x[ix].float()*(.85+.3*torch.rand(len(ix),1,1,1,device="cuda"))).clamp(0,255)
        goal=y[ix].float()
        g,_,_=m.perceive(im,t[ix])
        logits=m.ground(im/255,t[ix])
        delta=(g-goal)*g.new_tensor([18,18,1])
        loss=ground_loss(m,logits,goal,ix>=0)+F.smooth_l1_loss(delta,torch.zeros_like(delta),beta=.12)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        opt.step()
    v=score(m,val,30)
    print(epoch+1,v)
    rank=(v["within"],-v["xy_mm"]-v["height_mm"])
    if rank>best:
        best=rank
        snap.update(model=m.state_dict(),shift_epoch=epoch+1,shift_validation=v)
        save_atomic(out/"stack.pt",snap)
base=Policy(src).net
best_state=torch.load(out/"stack.pt",map_location="cpu",weights_only=True)
best_state["original_readout"]={k:v.cpu() for k,v in base.state_dict().items()
    if k.startswith(("ground.","spatial.","height."))}
save_atomic(out/"stack.pt",best_state)
new=Policy(out/"stack.pt").net
report={}
for domain in ["dim","test","workshop"]:
    data=load(domain,40)
    report[domain]=dict(before=score(base,data,40),after=score(new,data,40))
print(report)
(out/"metrics.json").write_text(json.dumps(report,indent=2))
