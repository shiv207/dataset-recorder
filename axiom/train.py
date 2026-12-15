"""Train AXIOM with masked chunk imitation, local AMP and resumable checkpoints."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
import tomllib

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from .data import ActionChunks, paired_layouts, read_episodes, training_stats
from .model import AXIOM, ModelConfig

LOSS_NAMES = ("motion", "tool", "feasibility", "attachment", "goal_xy", "goal_height", "destination")
LOSS_WEIGHTS = (1., .6, .35, .3, .8, .25, .35)


def vary_appearance(rgb):
    """Change table reflectance, striping, shading and sensor response without moving labels."""
    x = rgb.float()
    n, _, h, w = x.shape
    def uniform(low, high, channels=1):
        return torch.empty(n, channels, 1, 1, device=x.device).uniform_(low, high)

    y = torch.linspace(-1, 1, h, device=x.device)[None, None, :, None]
    u = torch.linspace(-1, 1, w, device=x.device)[None, None, None, :]
    level = x.mean(1, keepdim=True)
    background = ((x.amax(1, keepdim=True)-x.amin(1, keepdim=True) < 24)
                  & (level > 68) & (level < 230))
    stripes = torch.cos(u*uniform(-65,65) + y*uniform(-65,65)) > .78
    tint = uniform(-28, 28, 3) + uniform(-65, 45)
    table = level + tint - 22*stripes.float()
    varied = torch.where(background, table, level+(x-level)*uniform(.55,1.25))
    varied *= uniform(.67,1.28) + u*uniform(-.12,.12) + y*uniform(-.12,.12)
    varied += torch.randn_like(x)*uniform(0,6)
    return torch.where(uniform(0,1) < .15, x, varied.clamp(0,255))


def losses(model, batch, device, amp, augment=False):
    rgb, text, state, tool_id, motion, labels, masks, weights, goal = [item.to(device) for item in batch]
    if augment:
        rgb = vary_appearance(rgb)
    proposed = torch.cat((motion, labels[..., :1]), dim=-1)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        output = model(rgb, text, state, tool_id, candidates=proposed, return_goal=True)
    estimate, suction, success, contact = output[:4]
    motion_loss = F.smooth_l1_loss(estimate.float(), motion, reduction="none").mean(-1)
    binary = F.binary_cross_entropy_with_logits(torch.stack((suction, success, contact), dim=-1).float(),
                                                labels, reduction="none")
    components = torch.stack((motion_loss, weights * binary[..., 0], binary[..., 1], binary[..., 2]), dim=-1)
    counts = masks.sum((0, 1))
    sums = (masks * components).sum((0, 1))
    goal_sums = sums.new_zeros(2)
    goal_count = counts.new_zeros(2)
    if model.config.goal_head:
        heatmap, height = output[4:6]
        size = heatmap.shape[-1]
        grid = model.coords[:, :2].float()
        exponent = -.5 * ((grid - goal[:, :2, None, None]).square().sum(1)) / (2.1 / (size-1))**2
        probability = exponent.flatten(1).softmax(-1)
        score = -(probability * heatmap.flatten(1).float().log_softmax(-1)).sum(-1)
        altitude = F.smooth_l1_loss(height.float(), goal[:, 2], reduction="none")
        goal_sums = (torch.stack((score, altitude), dim=-1) * goal[:, 3:4]).sum(0)
        goal_count = goal[:, 3].sum().expand(2).to(counts.dtype)
    sums = torch.cat((sums, goal_sums))
    counts = torch.cat((counts, goal_count))
    destination_sum = sums.new_zeros(1)
    destination_count = counts.new_zeros(1)
    if model.config.destination_head:
        marked = goal[:, 4].ge(0)
        label = goal[:, 4].clamp_min(0).long()
        importance = torch.where(label == 0, 1., 6.)
        error = F.cross_entropy(output[-1].float(), label, reduction="none")
        destination_sum = (marked * importance * error).sum().reshape(1)
        destination_count = (marked * importance).sum().reshape(1).to(counts.dtype)
    sums = torch.cat((sums, destination_sum))
    counts = torch.cat((counts, destination_count))
    metrics = sums / counts.clamp_min(1)
    total = (metrics * metrics.new_tensor(LOSS_WEIGHTS)).sum()
    return total, sums.detach(), counts


def save_atomic(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def epoch(model, loader, device, amp, optimizer=None, scheduler=None, accumulation=1, augment=False):
    training = optimizer is not None
    model.train(training)
    sums = torch.zeros(len(LOSS_NAMES), device=device)
    counts = torch.zeros_like(sums)
    wave_gradient = None
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader):
            loss, component_sums, component_counts = losses(model, batch, device, amp, augment)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite imitation loss")
            sums += component_sums
            counts += component_counts
            if training:
                group_size = min(accumulation, len(loader) - (step // accumulation) * accumulation)
                (loss / group_size).backward()
                if step == 0 and model.config.backbone == "wave":
                    names = ("frequency", "damping", "phase")
                    wave_gradient = {
                        name: sum(getattr(block.spatial, name).grad.norm().item() for block in model.blocks)
                        for name in names
                    }
                    if not all(math.isfinite(value) and value > 0 for value in wave_gradient.values()):
                        raise FloatingPointError(f"Wave kernel gradients did not propagate: {wave_gradient}")
                if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
    values = (sums / counts.clamp_min(1)).tolist()
    named = dict(zip(LOSS_NAMES, values))
    named["total"] = sum(v * w for v, w in zip(values, LOSS_WEIGHTS))
    named["supervised_steps"] = [int(i) for i in counts.tolist()]
    if wave_gradient is not None:
        named["wave_gradient"] = wave_gradient
    return named


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/axiom_training.toml"))
    parser.add_argument("--data", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--samples-per-epoch", type=int)
    parser.add_argument("--real-step-envelope", type=float, nargs=2, metavar=("METRES", "RADIANS"),
                        help="Bound legacy physical commands to the intended policy step")
    parser.add_argument("--initialize", type=Path, help="Fine-tune from a local AXIOM checkpoint")
    parser.add_argument("--smoke-model", action="store_true", help="Use a compact wave field for the first overfit run")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--placement-head", action="store_true", help="Learn the marked destination from language")
    parser.add_argument("--grounding", action="store_true", help="Learn text-to-patch matching from paired layouts")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        settings = tomllib.load(stream)
    cfg = settings["training"]
    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else cfg["batch_size"]
    learning_rate = args.learning_rate if args.learning_rate is not None else cfg["learning_rate"]
    if min(epochs, batch_size, cfg["accumulation"]) <= 0:
        parser.error("Epochs, batch size and accumulation must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0 or (args.samples_per_epoch is not None
                                                                 and args.samples_per_epoch <= 0):
        parser.error("Learning rate and sample budget must be positive")
    if args.real_step_envelope is not None and not all(math.isfinite(x) and x > 0 for x in args.real_step_envelope):
        parser.error("Physical step limits must be finite and positive")
    root = args.output or Path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest.pt"
    if latest.exists() != args.resume:
        parser.error("Use --resume with an existing checkpoint directory, or pick an unused output directory")
    episodes = read_episodes(args.data or cfg["data"])
    paired_layouts(episodes)
    fingerprint = hashlib.sha256("\n".join(sorted(ep.fingerprint for ep in episodes)).encode()).hexdigest()
    stats = training_stats(episodes, args.real_step_envelope)
    source = None
    if args.initialize is not None:
        source = torch.load(args.initialize, map_location="cpu", weights_only=True)
        old = source["stats"]
        vocabulary = old["vocabulary"].copy()
        for word in stats["vocabulary"]:
            vocabulary.setdefault(word, len(vocabulary) + 2)
        stats = {"mean": old["mean"], "std": old["std"], "vocabulary": vocabulary}
    model_args = settings["model"].copy()
    if args.grounding:
        model_args["grounding"] = True
    if args.smoke_model:
        model_args.update(width=64, field=16, depth=3, radius=5)
    if args.baseline:
        model_args["backbone"] = "cnn"
    if args.placement_head:
        model_args["destination_head"] = True
    config = ModelConfig(vocab_size=len(stats["vocabulary"]) + 2, **model_args)
    loaders = {}
    generator = torch.Generator()
    for split in ("train", "validation", "test"):
        dataset = ActionChunks(episodes, split, stats, config.horizon, config.resolution, args.real_step_envelope)
        if not len(dataset):
            continue
        training = split == "train"
        budget = min(args.samples_per_epoch or len(dataset), len(dataset))
        sampler = RandomSampler(dataset, num_samples=budget, generator=generator) if training else None
        loaders[split] = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                                    generator=generator if training else None,
                                    num_workers=cfg["workers"], pin_memory=True,
                                    persistent_workers=cfg["workers"] > 0)
    if "train" not in loaders or "validation" not in loaders:
        parser.error("Successful RGB episodes are required in both train and validation splits")
    if not torch.cuda.is_available():
        raise RuntimeError("AXIOM training requires local CUDA PyTorch")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    amp = cfg["bf16"] and torch.cuda.is_bf16_supported(including_emulation=False)
    model = AXIOM(config).to(device, memory_format=torch.channels_last)
    if source is not None:
        old_config = ModelConfig(**source["model_config"])
        add_destination = config.destination_head and not old_config.destination_head
        adjusted = {**source["model_config"], "vocab_size": config.vocab_size}
        if config.grounding:
            adjusted["grounding"] = True
        if add_destination:
            adjusted["destination_head"] = True
        if ModelConfig(**adjusted) != config:
            raise ValueError("Fine-tuning requires the same model architecture as the local checkpoint")
        weights = source["model"].copy()
        if config.grounding:
            for key, value in model.state_dict().items():
                if key.startswith("grounding.") and key not in weights:
                    weights[key] = value
            prior_query = weights["grounding.query.weight"]
            query = model.grounding.query.weight.detach().cpu()
            query[:len(prior_query)] = prior_query
            weights["grounding.query.weight"] = query
        embedding = model.words.weight.detach().cpu()
        prior = weights["words.weight"]
        embedding[:len(prior)] = prior
        weights["words.weight"] = embedding
        if add_destination:
            for name in ("destination_logits.weight", "destination_logits.bias"):
                weights[name] = model.state_dict()[name]
        model.load_state_dict(weights)
    if config.grounding and not args.resume and (source is None or not old_config.grounding):
        from .grounding import warmup
        warmup(model.grounding, episodes, stats["vocabulary"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=cfg["weight_decay"])
    steps = epochs * math.ceil(len(loaders["train"]) / cfg["accumulation"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    run_config = {**cfg, "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate}
    if config.grounding:
        run_config["data"] = [str(path) for path in (args.data or cfg["data"])]
    if args.augment:
        run_config["augment"] = True
    if args.samples_per_epoch is not None:
        run_config["samples_per_epoch"] = args.samples_per_epoch
    if args.real_step_envelope is not None:
        run_config["real_step_envelope"] = args.real_step_envelope
    if source is not None:
        run_config["initial_checkpoint_sha256"] = hashlib.sha256(args.initialize.read_bytes()).hexdigest()
    start_epoch, best = 0, math.inf
    if args.resume:
        loaded = torch.load(latest, map_location="cpu", weights_only=True)
        if (loaded["dataset_version"] != fingerprint or ModelConfig(**loaded["model_config"]) != config
                or loaded["training_config"] != run_config):
            raise ValueError("Resume requires matching dataset, model and training configuration")
        model.load_state_dict(loaded["model"])
        optimizer.load_state_dict(loaded["optimizer"])
        scheduler.load_state_dict(loaded["scheduler"])
        torch.set_rng_state(loaded["rng_cpu"])
        torch.cuda.set_rng_state(loaded["rng_cuda"])
        start_epoch, best = loaded["epoch"], loaded["best_validation"]
    parameters = sum(p.numel() for p in model.parameters())
    seen_seeds = {ep.metadata["seed"] for ep in episodes if "seed" in ep.metadata}
    seen_seeds.update(ep.metadata["layout_seed"] for ep in episodes if "layout_seed" in ep.metadata)
    if source is not None:
        seen_seeds.update(source.get("seen_simulation_seeds", []))
    print(json.dumps({"device": torch.cuda.get_device_name(), "amp_bf16": amp, "parameters": parameters,
                      "dataset_version": fingerprint, "windows": {k: len(v.dataset) for k, v in loaders.items()}}),
          flush=True)
    for index in range(start_epoch, epochs):
        generator.manual_seed(seed + index)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        train = epoch(model, loaders["train"], device, amp, optimizer, scheduler, cfg["accumulation"], args.augment)
        validation = epoch(model, loaders["validation"], device, amp)
        report = {"epoch": index + 1, "train": train, "validation": validation,
                  "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                  "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                  "elapsed_s": time.perf_counter() - started}
        improved = validation["total"] < best
        if improved:
            best = validation["total"]
        snapshot = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "model_config": asdict(config),
                    "dataset_version": fingerprint, "seen_simulation_seeds": sorted(seen_seeds),
                    "stats": stats, "epoch": index + 1,
                    "training_config": run_config, "best_validation": best, "metrics": report,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}
        if source is not None and "target_decoder" in source:
            snapshot["target_decoder"] = source["target_decoder"]
        if improved:
            save_atomic(root / "best.pt", snapshot)
        save_atomic(latest, snapshot)
        with (root / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(report) + "\n")
        print(json.dumps(report), flush=True)
    if "test" in loaders:
        selected = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(selected["model"])
        report = {"epoch": selected["epoch"], "test": epoch(model, loaders["test"], device, amp)}
        (root / "test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
