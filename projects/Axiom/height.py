"""Refit the WAM contact-height readout on local Isaac imagery only."""
import argparse,hashlib,cv2
import numpy as np
import torch
from torch.nn import functional as F
from axiom.train import save_atomic
from axiom.data import encode
from .audit import P,CACHE
from .data import manifest
from .service import Policy


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true")
    optargs=parser.parse_args()
    torch.manual_seed(286)
    src=P/"models/real/best.pt"
    policy=Policy(src)
    model=policy.net
    model.local=optargs.local
    pairs={"train":[],"validation":[]}
    seeds=set(policy.seeds)
    digest=hashlib.sha256(src.read_bytes())
    for file in sorted((CACHE/"transfer-v3/resets").glob("*.npz")):
        seed=int(file.stem)
        seeds.add(seed)
        digest.update(file.read_bytes())
        split="validation" if seed%13==0 else "train"
        with np.load(file) as f:
            rgb=f["rgb"].transpose(2,0,1)
            for text,g in zip(f["instructions"],f["labels"]):
                pairs[split].append((rgb,encode(text,policy.vocab),g))
    for e in manifest()[0]:
        if e["real"] or e["split"]=="test" or not e["success"]:
            continue
        with np.load(P/"cache"/e["file"]) as f:
            pairs[e["split"]].append((f["rgb"][0].transpose(2,0,1),encode(e["text"],policy.vocab),e["goal"]))
    @torch.no_grad()
    def features(rows):
        out,errors=[],[]
        for i in range(0,len(rows),32):
            group=rows[i:i+32]
            if optargs.local:
                images=torch.tensor(np.stack([cv2.resize(rgb.transpose(1,2,0),(96,96),
                    interpolation=cv2.INTER_AREA) for rgb,_,_ in group]),device="cuda").permute(0,3,1,2)
            else:
                images=torch.stack([F.interpolate(torch.tensor(rgb,device="cuda")[None].float(),96,mode="area")[0]
                                    for rgb,_,_ in group])
            text=torch.tensor(np.stack([t for _,t,_ in group]),device="cuda")
            g,field,logit=model.perceive(images,text)
            errors.extend((183*np.linalg.norm(g[:,:2].cpu().numpy()-np.array([row[2][:2] for row in group]),axis=1)).tolist())
            extent=logit.sigmoid().square().sum((2,3)).clamp_min(1).sqrt()/10
            out.append(torch.cat((field,extent),1))
        print("XY mean,median,over8",np.mean(errors),np.median(errors),sum(e>8 for e in errors))
        return torch.cat(out),torch.tensor([float(y[2]) for _,_,y in rows],device="cuda")
    train,y=features(pairs["train"])
    val,z=features(pairs["validation"])
    opt=torch.optim.AdamW(model.height.parameters(),lr=.00035)
    def predict(x):
        return 1.2*model.height(x).flatten().tanh()
    def metric():
        return (predict(val)-z).abs().mean().item()*10
    best=metric()
    print("requests",len(y),len(z),"initial MAE mm",best)
    root=P/"models"/("local" if optargs.local else "refined")
    root.mkdir(exist_ok=True)
    snap=torch.load(src,map_location="cpu",weights_only=True)
    snap.update(seen_simulation_seeds=sorted(seeds),version=digest.hexdigest(),local=optargs.local)
    for i in range(40):
        for ix in torch.randperm(len(y),device="cuda").split(64):
            opt.zero_grad()
            F.smooth_l1_loss(predict(train[ix]),y[ix],beta=.15).backward()
            opt.step()
        score=metric()
        if score<best:
            best=score
            snap.update(model=model.state_dict(),height_epoch=i+1,height_mae_mm=score,
                        height_optimizer=opt.state_dict(),height_rng=torch.cuda.get_rng_state())
            save_atomic(root/"best.pt",snap)
            print(i+1,score)
    print("best",best)


if __name__=="__main__":
    main()
