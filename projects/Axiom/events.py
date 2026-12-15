"""Offline teleoperation adapter for sparse queued moves, never servo labels."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from axiom.data import physical_pose,relative_action,encode
from axiom.train import save_atomic
from .audit import P,ROOT
from .data import manifest
from .service import Policy


def events(rows,ep):
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        cmd=b["action"]
        t=cmd["motion_t_s"]
        if (t is None or cmd["target_pose"] is None or
                cmd["motion_sequence"]==a["action"]["motion_sequence"]):
            continue
        before=a["camera_t_s"],a["robot_t_s"]
        if None in before or not a["image"] or not (max(before)<=t<=min(before)+.32 and abs(before[0]-before[1])<=.05):
            continue
        choices=[s for s in rows[i+1:i+9] if s["robot_t_s"] is not None
                 and abs(s["robot_t_s"]-t-.4)<=.075 and s["action"]["motion_sequence"]==cmd["motion_sequence"]]
        if not choices:
            continue
        after=min(choices,key=lambda s:abs(s["robot_t_s"]-t-.4))
        current=physical_pose(a["state"]["end_effector_pose"])
        request=relative_action(current,physical_pose(cmd["target_pose"]),int(bool(cmd["suction_on"])))
        actual=relative_action(current,physical_pose(after["state"]["end_effector_pose"]),0)
        yield i,request,actual[:4],ep["success"] is True,after["robot_t_s"]-t


class EventHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(267,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.action=nn.Linear(64,5)
        self.effect=nn.Sequential(nn.Linear(69,64),nn.SiLU(),nn.Linear(64,4))

    def forward(self,x,action=None):
        h=self.state(x)
        a=self.action(h)
        if action is None:
            action=torch.cat((a[:,:4],a[:,4:].sigmoid()),1)
        return a,self.effect(torch.cat((h,action),1))


def run(name):
    torch.manual_seed(735)
    model=Policy(P/'models'/name/'best.pt')
    groups={k:[] for k in ('train','validation','test')}
    for ep in manifest()[0]:
        if not ep['real']:
            continue
        raw=[json.loads(l) for l in (ROOT/ep['path']/'data.jsonl').read_bytes().splitlines()]
        with np.load(P/'cache'/ep['file']) as f:
            rgb,state=f['rgb'],f['states']
            for i,a,y,ok,dt in events(raw,ep):
                groups[ep["split"]].append((rgb[i].copy(),state[i].copy(),encode(ep['text'],model.vocab),a,y,ok,dt))
    head=EventHead().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003)
    scale=torch.tensor([.1,.1,.1,.5,1.],device='cuda')
    def prepare(items):
        rgb,state,text,a,y,ok,dt=[torch.as_tensor(np.stack(v),device='cuda') for v in zip(*items)]
        with torch.no_grad():
            f=torch.cat([model.net.perceive(rgb[i:i+32].permute(0,3,1,2),text[i:i+32])[1] for i in range(0,len(rgb),32)])
        return torch.cat((f,state),1),a.float()/scale,y.float()/scale[:4],ok,dt
    data={k:prepare(g) for k,g in groups.items()}
    mean=data["train"][0].mean(0)
    std=data["train"][0].std(0).clamp_min(.02)
    def score(split):
        x,a,y,ok,dt=data[split]
        pred,effect=head(((x-mean)/std).clamp(-4,4),a)
        motion=F.smooth_l1_loss(pred[ok,:4],a[ok,:4])
        tool=F.binary_cross_entropy_with_logits(pred[ok,4],a[ok,4])
        loss=motion+.1*tool+F.smooth_l1_loss(effect,y)
        return loss,dict(count=len(x),successful_commands=int(ok.sum()),dt_s=float(dt.mean()),
                         effect_mm=float((effect[:,:3]-y[:,:3]).norm(dim=1).mean().detach()*100),
                         stationary_mm=float(y[:,:3].norm(dim=1).mean()*100),
                         command_mm=float((pred[ok,:3]-a[ok,:3]).norm(dim=1).mean().detach()*100))
    best=float('inf')
    out=P/'models'/name/'events.pt'
    for i in range(200):
        opt.zero_grad()
        loss,_=score('train')
        loss.backward()
        opt.step()
        with torch.no_grad():
            val,_=score('validation')
            if val<best:
                best=float(val)
                save_atomic(out,dict(weights=head.state_dict(),epoch=i+1,mean=mean,std=std,scale=scale))
    head.load_state_dict(torch.load(out,weights_only=True)['weights'])
    report={k:score(k)[1] for k in data}
    print(report)
    (P/'runs'/(name+'-events.json')).write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    run(parser.parse_args().name)
