"""Fine-tune AXIOM's spatial and height predictions from rendered paired requests."""
import hashlib
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .transfer import BASE, DATA, CACHE
from .data import read_episodes, encode, image_path, state_vector
from .model import AXIOM, ModelConfig
from .train import save_atomic
from .workspace import goal_training_label

ROOT = CACHE / "transfer-v3"


def dataset(paths, vocabulary):
    train, val = [], []
    def add(rows, rgb, pose, joints, text, label):
        state = state_vector(pose, joints, False, np.zeros(5))
        rows.append((rgb.transpose(2,0,1), encode(text, vocabulary), state, np.asarray(label, np.float32)))
    for path in paths:
        with np.load(path) as f:
            rgb = f["rgb"]
            for text, label in zip(f["instructions"], f["labels"]):
                add(val if int(path.stem) % 13 == 0 else train, rgb, f["pose"], f["joints"], text, label)
    for ep in read_episodes([DATA]):
        if ep.split != "train":
            continue
        row = ep.rows[0]
        with Image.open(image_path(ep, row)) as im:
            rgb = np.array(im.convert("RGB"))
        for _ in range(3):
            add(train, rgb, row["pose"], row["joints"], row["instruction"], goal_training_label(ep.metadata["scene"]))
    return [[torch.from_numpy(np.stack(x)).cuda() for x in zip(*rows)] for rows in (train,val)]


def epoch(model, batch, opt=None):
    model.train(opt is not None)
    n = len(batch[0])
    order = torch.randperm(n, device="cuda") if opt else torch.arange(n,device="cuda")
    metrics = []
    for ids in order.split(12):
        rgb,text,state,goal = (x[ids] for x in batch)
        if opt:
            rgb = (rgb.float()*torch.empty(len(ids),1,1,1,device="cuda").uniform_(.80,1.16)
                   + torch.randn(len(ids),3,1,1,device="cuda")*3).clamp(0,255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(rgb, text, state, torch.zeros_like(ids), return_goal=True)
        logits, height = out[4].float().flatten(1), out[5].float()
        grid = model.coords[0,:2].flatten(1).T.float()
        distance = (grid[None]-goal[:,None,:2]).square().sum(2)
        target = (-distance/(2*(1.65/(model.config.field-1))**2)).softmax(1)
        score = -(target * logits.log_softmax(1)).sum(1)
        loss = score + 2*F.smooth_l1_loss(height,goal[:,2],reduction="none")
        if opt:
            opt.zero_grad(set_to_none=True)
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            local = (grid[None]-grid[logits.argmax(1),None]).abs().amax(2) < 4.1/(model.config.field-1)
            xy = logits.masked_fill(~local,-torch.inf).softmax(1) @ grid
            mm = (xy-goal[:,:2]).norm(dim=1)*183
            metrics.append(torch.stack((loss.detach(),mm,(height-goal[:,2]).abs()*10,(mm>8).float()),1))
    return dict(zip(("loss","xy_mm_approx","z_mm","over8_fraction"), torch.cat(metrics).mean(0).tolist()))


def main():
    torch.manual_seed(783)
    paths = sorted((ROOT/"resets").glob("*.npz"))
    if len(paths)<350:
        raise ValueError("Incomplete reset bank")
    digest = hashlib.sha256(BASE.read_bytes())
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    source = torch.load(BASE, map_location="cpu", weights_only=True)
    train,val = dataset(paths,source["stats"]["vocabulary"])
    model = AXIOM(ModelConfig(**source["model_config"])).to("cuda",memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(),lr=.000055, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,12)
    latest = ROOT/"latest.pt"
    seeds = sorted(set(source["seen_simulation_seeds"]) | {int(p.stem) for p in paths})
    start, best = 0, float("inf")
    if latest.exists():
        source = torch.load(latest,map_location="cpu",weights_only=True)
        if source["dataset_version"] != digest.hexdigest():
            raise ValueError("Changed inputs")
        opt.load_state_dict(source["optimizer"])
        scheduler.load_state_dict(source["scheduler"])
        start,best = source["epoch"],source["best_validation"]
        torch.cuda.set_rng_state(source["rng_cuda"])
    model.load_state_dict(source["model"])
    print("Training requests",len(train[0]),"validation",len(val[0]),flush=True)
    with torch.no_grad():
        print("Starting validation",epoch(model,val),flush=True)
    for i in range(start,12):
        metrics = dict(epoch=i+1, train=epoch(model,train,opt))
        scheduler.step()
        with torch.no_grad():
            metrics["validation"] = epoch(model,val)
        metrics["peak_allocated_mb"] = torch.cuda.max_memory_allocated()//2**20
        score = metrics["validation"]["loss"]
        snapshot = dict(model=model.state_dict(), model_config=source["model_config"],
                        target_decoder=source["target_decoder"], stats=source["stats"],
                        seen_simulation_seeds=seeds, dataset_version=digest.hexdigest(),
                        optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                        rng_cuda=torch.cuda.get_rng_state(), epoch=i+1, best_validation=min(best,score),
                        seed=783,metrics=metrics)
        if score<best:
            best=score
            save_atomic(ROOT/"best.pt",snapshot)
        save_atomic(latest,snapshot)
        print(json.dumps(metrics),flush=True)
        with (ROOT/"metrics.jsonl").open("a") as log:
            print(json.dumps(metrics), file=log)


if __name__ == "__main__":
    main()
