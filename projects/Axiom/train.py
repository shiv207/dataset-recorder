"""Local WAM training. All random initializations are local."""
import argparse,json,math,time,hashlib
import torch
from torch.nn import functional as F
from axiom.train import save_atomic
from .model import WAM
from .data import P,Bank,H,manifest


def mean(value,weight):
    return (value*weight).sum()/weight.sum().clamp_min(1)


def ground_loss(m,logits,goal,known):
    d=(m.grid-goal[:,:2,None,None]).square().sum(1)
    radius=(.038+.01*goal[:,2,None,None])/.365
    inside=d < (.82*radius).square()
    outside=d > (1.65*radius).square()
    v=logits[:,0].float()
    return mean(F.softplus(-v),inside&known[:,None,None])+mean(F.softplus(v),outside&known[:,None,None])


def losses(m,b,teacher=0.,baseline=False):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        g,mask,a,w,r,pred,truth=m(b,teacher)
    known=~b["real"]
    loc=ground_loss(m,mask,b["goal"],known)+mean(
        F.smooth_l1_loss((g-b["goal"])*g.new_tensor([25,25,1]),torch.zeros_like(g),reduction="none").sum(1),known)
    labels=b["success"][b["owner"]]
    valid=b["mask"]
    gt=b["actions"][:,:H]/m.units
    expert=valid&(labels[:,None]==1)&~b["mistake"][:,:H]&~b["recovery"][:,:H]
    expert &= gt[:,:,:3].norm(dim=2)<2.3
    weights=expert.float()
    weights[:,0]*=4
    motion=mean(F.smooth_l1_loss(a[:,:,:4],gt[:,:,:4],reduction="none").mean(-1),weights*b["fresh"][:,:H])
    suction=mean(F.binary_cross_entropy_with_logits(a[:,:,4],gt[:,:,4],reduction="none"),weights)
    delta=(b["poses"][:,1:]-b["poses"][:,:1])/m.units[:4]
    delta[:,:,3]=torch.atan2((delta[:,:,3]*.05).sin(),(delta[:,:,3]*.05).cos())/.05
    pose=(w[:,:,:4]-delta).abs()
    visual=(b["visual"][:,1:]-b["visual"][:,:1])*10
    diff=(w[:,:,4:196]-visual).square().mean(-1)
    align=(pred-truth.detach()).square().mean(-1)
    spread=F.relu(.25-truth[:,0].std(0,unbiased=False)).mean()
    world=mean(pose.mean(-1)+diff+.2*align,valid)+spread
    outcome=F.binary_cross_entropy_with_logits(w[:,:,196],labels.clamp_min(0)[:,None].expand_as(valid),reduction="none")
    success=mean(outcome,valid&(labels[:,None]>=0))
    contact=b["attached"][:,1:]
    success+=mean(F.binary_cross_entropy_with_logits(w[:,:,197],contact.float().clamp_min(0),reduction="none"),
                  valid&(contact>=0))
    rec=b["recovery"][:,0]&valid[:,0]
    recovery=mean((r-gt[:,0]).abs().mean(-1),rec)
    total=5*motion+suction+.4*loc+recovery
    if not baseline:
        total=total+.5*world+.2*success
    stats=[total,motion,suction,world,success,loc,recovery,
           mean(((a[:,:,4]>0)==gt[:,:,4]).float(),expert),
           mean((g[:,:2]-b["goal"][:,:2]).norm(dim=1)*183,known)]
    for j in [0,3,7]:
        stats.append(mean(pose[:,j,:3].norm(dim=-1)*10,valid[:,j]))
    return total,torch.stack(stats).detach()


def warmup(m,bank):
    opt=torch.optim.AdamW(m.ground.parameters(),lr=.012)
    fixed=bank.fixed
    for step in range(160):
        idx=torch.randint(bank.count,(32,),device="cuda")
        rgb=fixed["initial"][idx].float()/255
        rgb=rgb*torch.empty(32,1,1,1,device="cuda").uniform_(.65,1.2)
        loss=ground_loss(m,m.ground(rgb,fixed["text"][idx]),fixed["goal"][idx],~fixed["real"][idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("Grounding",float(loss.detach()))


def epoch(m,bank,seed,baseline,opt=None,teacher=0.,tiny=False):
    m.train(opt is not None)
    logs=[]
    if opt: opt.zero_grad()
    batches=bank.batches(seed,group=16,steps=20,full=True)
    for j,b in enumerate(batches):
        with torch.set_grad_enabled(opt is not None):
            loss,stats=losses(m,b,teacher,baseline)
        logs.append(stats)
        if opt:
            (loss/2).backward()
            if j%2:
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad()
    if opt and len(logs)%2:
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad()
    names="total motion tool world success location recovery tool_acc xy_mm h1_mm h4_mm h8_mm".split()
    return dict(zip(names,torch.stack(logs).mean(0).tolist()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--real",action="store_true")
    p.add_argument("--init")
    a=p.parse_args()
    assert '5060' in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported()
    torch.manual_seed(428)
    entries,vocab,version=manifest()
    folder=P/"models"/a.name
    folder.mkdir(parents=True,exist_ok=True)
    ck=folder/"latest.pt"
    train=[e for e in entries if not e["real"] and e["split"]=="train"]
    val=[e for e in entries if not e["real"] and e["split"]=="validation"]
    if a.tiny:
        train=[e for e in train if e["success"]][-15:-5]
        val=train
    if a.real:
        train=train[::8]+[e for e in entries if e["real"] and e["split"]=="train"]
        val+=[e for e in entries if e["real"] and e["split"]=="validation"]
    seeds=sorted({e[k] for e in entries if not e["real"] for k in ("seed","layout")})
    m=WAM(len(vocab)+2).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.000035 if a.real else .0007,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=1e-5)
    start,best=0,float("inf")
    if ck.exists() or a.init:
        old=torch.load(ck if ck.exists() else P/"models"/a.init/"best.pt",map_location="cpu",weights_only=True)
        assert old["vocab"]==vocab
        m.load_state_dict(old["model"])
        if ck.exists():
            assert old["version"]==version and old["config"]==vars(a)
            opt.load_state_dict(old["optimizer"])
            sched.load_state_dict(old["scheduler"])
            start,best=old["epoch"],old["best"]
            torch.cuda.set_rng_state(old["rng"])
    print("parameters",sum(p.numel() for p in m.parameters()),"episodes",len(train),len(val))
    t=Bank(train,vocab)
    v=t if a.tiny else Bank(val,vocab)
    if not start and not a.init:
        warmup(m,t)
        print("before",epoch(m,v,42,a.baseline))
    for i in range(start,a.epochs):
        now=time.time()
        tr=epoch(m,t,428+i,a.baseline,opt,0 if a.init else max(0.,1-i/max(1,a.epochs//3)))
        sched.step()
        va=epoch(m,v,42,a.baseline)
        score=5*va["motion"]+va["tool"]+.4*va["location"]
        report=dict(epoch=i+1,train=tr,val=va,seconds=time.time()-now,peak_mib=torch.cuda.max_memory_allocated()//2**20)
        print(json.dumps(report))
        snap=dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                  rng=torch.cuda.get_rng_state(),vocab=vocab,version=version,config=vars(a),epoch=i+1,
                  best=min(best,score),seen_simulation_seeds=seeds,report=report)
        if score<best:
            save_atomic(folder/"best.pt",snap)
            best=score
        save_atomic(ck,snap)
        with (folder/"metrics.jsonl").open("a") as f:
            print(json.dumps(report),file=f)


if __name__=="__main__":
    main()
