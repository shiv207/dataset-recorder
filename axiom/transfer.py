"""Resumable simulation-only domain adaptation and paired promotion checks."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

from .isaac import CACHE, ROOT
from .mesh_run import ASSET
from .adaptation import initial, update

BASE = CACHE / "checkpoints/paired-v1/timed.pt"
DATA = CACHE / "datasets/paired-v1"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def fit(source, destination, report=None):
    import torch
    from .train import save_atomic
    state = torch.load(source, weights_only=True, map_location="cpu")
    if report is None:
        state["adaptation"] = initial()
    else:
        state["adaptation"] = update(state["adaptation"], report["rollouts"])
        state["seen_simulation_seeds"] = sorted(set(state["seen_simulation_seeds"]) |
                                               set(state["adaptation"]["seeds"]))
    save_atomic(destination, state)
    save(destination.with_suffix(".json"), state["adaptation"])


def evaluate(root, name, checkpoint, domain, seed, count, objects=2, replay=None, faint=False, capture=0, bracket=False):
    path = root / (name + ".json")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        command = [ROOT / "scripts/isaac.cmd", "axiom.evaluate", "--asset", ASSET, "--checkpoint", checkpoint,
                   "--data", DATA, "--policy-device", "cuda", "--camera-mount", "fiducial",
                   "--random-home", "--control", "chunk", "--budget", "75", "--objects", str(objects),
                   "--selector", "paired" if objects == 2 else "color",
                   "--seed", str(seed), "--trials", str(count), "--report", tmp]
        if faint:
            command.append("--faint-markers")
        if bracket:
            command.append("--bracket")
        if capture:
            command.extend(["--capture-trials",str(capture)])
        if domain:
            command.extend(["--domain", domain])
        if domain == "train":
            command.append("--learn-domain")
            if replay:
                command.extend(["--lighting-replay", replay])
        print("Starting", name, flush=True)
        with path.with_suffix(".log").open("ab") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        tmp.replace(path)
    report = json.loads(path.read_bytes())
    if (report["trials"] != count or report["objects"] != objects or
            any(not seed <= r["seed"] < seed + 3*count or
                (r.get("environment") or {}).get("domain") != domain for r in report["rollouts"])):
        raise ValueError(f"Incompatible saved rollouts in {path}")
    print(name, report["successes"], "/", report["trials"], flush=True)
    return report


def compare(reference, candidate):
    """Compare the same requests, preserving failed calibration in the denominator."""
    def key(row):
        return row["seed"], row["instruction"], row["environment"]

    left, right = reference["rollouts"], candidate["rollouts"]
    if not left or list(map(key, left)) != list(map(key, right)):
        raise ValueError("Unmatched evaluation requests")
    summary = dict(trials=len(left), base=sum(r["success"] for r in left),
                   selected=sum(r["success"] for r in right),
                   gained=sum(b["success"] and not a["success"] for a,b in zip(left,right)),
                   lost=sum(a["success"] and not b["success"] for a,b in zip(left,right)),
                   calibration_failures=sum("calibration_error" in r for r in right),
                   rejected_commands=sum(r["rejected_actions"] for r in right))
    summary["by_palette"] = {}
    # Requests for different colors on one layout are correlated.
    layouts = {}
    for a, b in zip(left, right):
        totals = layouts.setdefault(a["seed"], [0, 0])
        totals[0] += int(b["success"]) - int(a["success"])
        totals[1] += 1
    summary["layouts"] = len(layouts)
    sample = np.asarray(list(layouts.values()))
    draws = np.random.default_rng(42).integers(len(sample), size=(10000, len(sample)))
    delta, size = sample[draws].sum(axis=1).T
    summary["paired_delta_pp_95_bootstrap"] = np.round(np.percentile(100*delta/size, [2.5,97.5]), 2).tolist()
    for row in right:
        group = str((row["environment"] or {}).get("palette", "original"))
        counts = summary["by_palette"].setdefault(group, dict(success=0, trials=0))
        counts["trials"] += 1
        counts["success"] += int(row["success"])
    return summary


def review(comparison):
    """Offline screening only. Never switch live weights."""
    reasons = []
    for name in ("test", "original", "workshop"):
        result = comparison.get(name)
        if not result:
            reasons.append(f"Missing {name} evaluation")
            continue
        if result["selected"] < result["base"]:
            reasons.append(f"Regression on {name}")
        if result["rejected_commands"]:
            reasons.append(f"Rejected commands on {name}")
        if name == "test" and (result["trials"] < 100 or result["selected"] <= .95*result["trials"]):
            reasons.append("Need over 95% on at least 100 shifted requests")
    return dict(passed_screen=not reasons, reasons=reasons)


def visual_replay(root):
    folder = root / "visual"
    if not (folder / "test.json").exists():
        command = [sys.executable, "-u", "-m", "axiom.train", "--data", DATA, "--initialize", BASE,
                   "--grounding", "--augment", "--epochs", "8", "--samples-per-epoch", "1400",
                   "--learning-rate", ".00008", "--output", folder]
        if (folder / "latest.pt").exists():
            command.append("--resume")
        print("Training visual backbone", flush=True)
        with (root / "visual.log").open("ab") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    return folder / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE / "transfer-v1")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--batch", type=int, default=60)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--visual-replay", action="store_true")
    parser.add_argument("--stress", action="store_true", help="Measure original and workshop generalization")
    args = parser.parse_args()
    if args.stress and not args.final:
        parser.error("--stress requires --final")
    if not 1 <= args.rounds <= 100 or not 2 <= args.batch <= 500 or args.batch % 2:
        parser.error("Use 1-100 rounds and an even rollout count of 2-500")
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "plan.json"
    selection = root / "selection.json"
    completed = json.loads(selection.read_bytes())["round"] if selection.exists() else 0
    plan = dict(batch=args.batch, base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest())
    if args.visual_replay:
        plan["visual_replay"] = True
    if manifest.exists() and json.loads(manifest.read_bytes()) != plan:
        parser.error("Base checkpoint or batch changed. Use a new output folder.")
    save(manifest, plan)
    base = visual_replay(root) if args.visual_replay else BASE
    current = root / "round-0.pt"
    if not current.exists():
        fit(base, current)
    best = base
    score = evaluate(root, "validation-base", base, "validation", 920000, 40)["successes"]
    for i in range(1, args.rounds+1):
        seed = (2200000 if args.visual_replay else 2000000) + i*1000
        replay = root / f"training-{i-1}.json" if i >= 3 else None
        report = evaluate(root, f"training-{i}", current, "train", seed, args.batch, replay=replay)
        candidate = root / f"round-{i}.pt"
        if not candidate.exists():
            fit(current, candidate, report)
        current = candidate
        val = evaluate(root, f"validation-{i}", candidate, "validation", 920000, 40)
        if val["successes"] > score:
            best, score = candidate, val["successes"]
        if i == args.rounds and i >= completed:
            save(selection, dict(checkpoint=str(best), successes=score, round=i))
    if args.final:
        seed = (3200000 if args.visual_replay else 3000000) + args.rounds*1000
        suites = [("test", seed, 100, 2)]
        if args.stress:
            suites += [(None, seed+200, 40, 2), ("workshop", seed+400, 40, 3)]
        comparison = {}
        for domain, start, trials, objects in suites:
            label = domain or "original"
            reports = [evaluate(root, f"{label}-{args.rounds}-{name}", model, domain, start, trials, objects)
                       for name, model in [("base", BASE), ("selected", best)]]
            comparison[label] = compare(*reports)
            save(root / f"comparison-{args.rounds}.json", comparison)
        save(root / f"review-{args.rounds}.json", review(comparison))


if __name__ == "__main__":
    main()
