"""Train a receding-horizon action decoder with a remembered visual target."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import paired_layouts, read_episodes
from .train import save_atomic
from .workspace import goal_from_image, goal_training_label
from .kinematics import CUP_DROP

HORIZON = 8


def features(goal, pose, suction, previous, initial, step):
    delta = np.asarray(goal) - np.asarray(pose[:3])
    # Millimetres relative to the estimated top face in the robot frame.
    delta = delta * 1000
    delta[2] += CUP_DROP * 1000
    travel = np.linalg.norm(np.asarray(initial[:3]) - (np.array(goal) + [0, 0, CUP_DROP+.0615]))
    progress = np.clip((step - np.ceil(travel/.009))/10, -2., 3.)
    length = np.linalg.norm(delta[:2])
    return np.asarray([*np.arcsinh(delta / 10), *(delta[:2] / max(length, 3)),
                       np.log1p(length), float(suction), *np.arcsinh(np.asarray(previous[:3])*200), progress],
                      dtype=np.float32)


def decoder(inputs=11):
    return nn.Sequential(nn.Linear(inputs, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, HORIZON*5))


def examples(episodes, split, device):
    inputs, targets, valid = [], [], []
    for ep in episodes:
        if ep.split != split or not ep.metadata["success"]:
            continue
        scene = ep.metadata["scene"]
        goal = goal_from_image(*goal_training_label(scene))
        actions = np.asarray([row["action"] for row in ep.rows], dtype=np.float32)
        for i, row in enumerate(ep.rows):
            inputs.append(features(goal, row["pose"], row["suction"], actions[i-1] if i else [0]*3,
                                   ep.rows[0]["pose"], i))
            chunk = actions[i:i+HORIZON]
            targets.append(np.pad(chunk, ((0, HORIZON-len(chunk)), (0, 0))))
            valid.append(np.arange(HORIZON) < len(chunk))
    return [torch.as_tensor(np.stack(a), device=device) for a in (inputs, targets, valid)]


def objective(model, batch):
    x, action, valid = batch
    y = model(x).reshape(-1, HORIZON, 5)
    motion = F.smooth_l1_loss(y[:, :, :4], action[:, :, :4]*1000, reduction="none").mean(-1)
    tool = F.binary_cross_entropy_with_logits(y[:, :, 4], action[:, :, 4], reduction="none")
    weights = valid.float()
    weights[:, 0] *= 4
    return ((motion + tool*2)*weights).sum()/weights.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new checkpoint path")
    torch.manual_seed(608)
    episodes = read_episodes([args.data])
    pairs = paired_layouts(episodes)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fingerprint = hashlib.sha256("\n".join(sorted(ep.fingerprint for ep in episodes)).encode()).hexdigest()
    if not pairs or fingerprint != source["dataset_version"] or set(pairs) - set(source["seen_simulation_seeds"]):
        parser.error("Use the same paired training layouts as the visual checkpoint")
    train, val, test = [examples(episodes, s, "cuda") for s in ("train", "validation", "test")]
    model = decoder().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
    best = float("inf")
    for epoch in range(100):
        for ids in torch.randperm(len(train[0]), device="cuda").split(128):
            loss = objective(model, [x[ids] for x in train])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        with torch.no_grad():
            score = objective(model, val).item()
        if score < best:
            best = score
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            selected = epoch + 1
    model.load_state_dict(weights)
    metrics = dict(epoch=selected, validation=best, test=objective(model, test).item())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(args.output, {k: source[k] for k in ("model", "model_config", "stats",
                "dataset_version", "seen_simulation_seeds")} | dict(target_decoder=weights, decoder_metrics=metrics))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
