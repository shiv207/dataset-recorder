"""Held-out multistep error, shuffled-action control and recorded dry run."""
import argparse,json
import numpy as np
import torch
from .service import Policy
from .data import manifest,Bank,P
from axiom.kinematics import ik


@torch.inference_mode()
def measure(policy,bank):
    m=policy.net
    chunks=[]
    spread=[]
    for b in bank.batches(42):
        _,_,a,w,_,pred,truth=m(b)
        spread.append(torch.stack((pred[:,0].std(0,unbiased=False).mean(),
                                   truth[:,0].std(0,unbiased=False).mean())))
        delta=b["poses"][:,1:,:3]-b["poses"][:,:1,:3]
        actual=b["visual"][:,1:]-b["visual"][:,:1]
        labels=b["success"][b["owner"]]
        gt=b["actions"][:,:-1]
        result=[b["mask"],(delta*1000).norm(dim=2),
                (w[:,:,:3]*10-delta*1000).norm(dim=2),
                (actual-w[:,:,4:196]/10).square().mean(2),
                actual.square().mean(2), (pred-truth).square().mean(2),
                (w[:,:,196].sigmoid()-labels[:,None]).square(),
                labels[:,None].expand_as(b["mask"]),
                (a[:,:,:3]*10-gt[:,:,:3]*1000).norm(dim=2),
                ((a[:,:,4]>0)==gt[:,:,4]).float()]
        b["actions"]=b["actions"].roll(1,0)
        other=m(b)[3]
        result.append((other[:,:,:3]*10-delta*1000).norm(dim=2))
        result.append(b["fresh"][:,:-1])
        chunks.append(torch.stack(result).cpu())
    x=torch.cat(chunks,1)
    out={}
    if not policy.baseline:
        out["mean_batch_latent_std"]=dict(zip(("predicted","observed"),torch.stack(spread).mean(0).tolist()))
    for j in (0,3,7):
        y=x[:,x[0,:,j]>0,j]
        if not y.shape[1]:
            out[j+1]=dict(transitions=0)
            continue
        human=y[7]==1
        issued=human&(y[11]>0)
        stats=dict(transitions=y.shape[1],commands=int(issued.sum()),
                   motion_mm=float(y[8,issued].mean()) if issued.any() else None,
                   tool_acc=float(y[9,human].mean()) if human.any() else None)
        if not policy.baseline:
            stats.update(no_move_mm=float(y[1].mean()),pose_mm=float(y[2].mean()),shuffle_mm=float(y[10].mean()),
                         visual_rmse=float(y[3].mean().sqrt()),persistence_rmse=float(y[4].mean().sqrt()),
                         latent_rmse=float(y[5].mean().sqrt()),success_brier=float(y[6,y[7]>=0].mean()))
        out[j+1]=stats
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--dry-run",action="store_true",required=True)
    a=p.parse_args()
    policy=Policy(P/"models"/a.name/"best.pt")
    rows,_,_=manifest()
    report={}
    for real,key in [(False,"synthetic"),(True,"real")]:
        group=[e for e in rows if e["split"]=="test" and e["real"]==real]
        report[key]=measure(policy,Bank(group,policy.vocab))
    from axiom.data import read_episodes, image_path
    from PIL import Image
    folder=P.parents[1]/group[0]["path"]
    ep=next(e for e in read_episodes([folder.parent]) if e.folder==folder)
    row=ep.rows[0]
    with Image.open(image_path(ep,row)) as img:
        action=policy.step(np.asarray(img),row["pose"],row["joints"],row["instruction"],row["suction"])
    target=np.array(row["pose"])+action["motion"][0]
    try:
        joints=ik(target,reference=row["joints"])
    except ValueError:
        joints=None
    report["dry_run"]=dict(episode=group[0]["path"],target=target.tolist(),ik=joints,
                           armed=False,command_sent=False,prediction=action)
    print(report["synthetic"],report["real"])
    (P/"runs"/(a.name+"-metrics.json")).write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
