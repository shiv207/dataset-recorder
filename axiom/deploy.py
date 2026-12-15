"""Run a checkpoint against a recorded camera frame and pose without opening serial ports."""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image
import torch

from .data import image_path, read_episodes
from .kinematics import ik, wrap
from .policy import Policy
from .safety import Interlocks, Limits, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--wam", action="store_true", help="Replay one WAM pickup reset, disarmed")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--instruction")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--limits", type=Path, help="Run an offline guard check with calibrated SI limits")
    parser.add_argument("--duration", type=float, default=.1, help="Proposed action duration for the guard")
    args = parser.parse_args()
    if args.step < 0 or args.repeats < 1:
        parser.error("Step must be nonnegative and repeats must be positive")
    episodes = read_episodes([args.episode.parent])
    ep = next((entry for entry in episodes if entry.folder == args.episode.resolve()), None)
    if ep is None or args.step >= len(ep.rows) or not ep.rows[args.step]["image"]:
        parser.error("Select a published episode and a step with an RGB frame")
    row = ep.rows[args.step]
    with Image.open(image_path(ep, row)) as image:
        rgb = np.array(image.convert("RGB"))
    instruction = args.instruction or row["instruction"]
    if args.wam:
        from projects.Axiom.service import Policy as WorldPolicy
        if args.step or row["tool_id"] != 0:
            parser.error("WAM replay supports initial suction-tool observations only")
        policy = WorldPolicy(args.checkpoint,args.device)
        if policy.baseline:
            parser.error("Action-only comparisons do not supply a feasibility score")
    else:
        policy = Policy(args.checkpoint, args.device)

    def predict():
        if args.wam:
            return policy.step(rgb,row["pose"],row["joints"],instruction,row["suction"])
        return policy.predict(rgb, instruction, row["pose"], row["joints"], row["suction"], tool_id=row["tool_id"])

    predict()
    timings = []
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(args.repeats):
        started = time.perf_counter()
        prediction = predict()
        timings.append(1000 * (time.perf_counter() - started))
    pose = row["pose"]
    delta = prediction["motion"][0]
    target = [*(a + b for a, b in zip(pose[:3], delta[:3])), wrap(pose[3] + delta[3])]
    try:
        joint_target = ik(target, reference=row["joints"])
    except ValueError:
        joint_target = None
    guard = None
    if args.limits is not None:
        limits = Limits.from_dict(json.loads(args.limits.read_text(encoding="utf-8")))
        try:
            guarded_target, _ = validate(limits, Interlocks(True, True, False, 0.), pose, row["joints"],
                                         delta, (0.,)*4, args.duration, suction_now=row["suction"],
                                         suction_next=prediction["suction"][0] >= .5,
                                         feasibility=prediction["feasibility"][0])
            guard = {"pass": True, "simulated_interlocks": True, "target_m_rad": guarded_target}
        except ValueError as exc:
            guard = {"pass": False, "simulated_interlocks": True, "reason": str(exc)}
    print(json.dumps({"mode": "disarmed_replay", "episode": row["episode_id"], "step": args.step,
                      "instruction": instruction, "source": row["source"], "device": args.device,
                      "median_inference_ms": statistics.median(timings),
                      "peak_allocated_mib": (torch.cuda.max_memory_allocated() / 2**20
                                             if args.device == "cuda" else None),
                      "first_target_m_rad": target, "ik_joint_target_rad": joint_target,
                      "guard": guard, "predictions": prediction}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
