"""Score held-out recording frames and profile checkpoint inference on the RTX 5060."""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .data import image_path, read_episodes
from .kinematics import wrap
from .policy import Policy
from .workspace import TABLE_Z, goal_from_image


def run(policy, episodes, samples):
    elapsed, motion_error, angles, goal_xy, goal_height = [], [], [], [], []
    correct_suction, correct_transition, correct_feasibility = [], [], []
    for episode in episodes:
        rows = episode.rows
        regular = np.linspace(0, len(rows)-1, min(samples, len(rows)), dtype=int).tolist()
        important = [i for i, r in enumerate(rows) if r.get("phase") == "ACTUATE"
                     or r["action"][4] != r["suction"]]
        for i in sorted(set(regular + important)):
            row = rows[i]
            if row["image"] is None:
                continue
            with Image.open(image_path(episode, row)) as camera:
                rgb = np.array(camera.convert("RGB"))
            prev = rows[i-1]["action"] if i else None
            prev = prev if prev is not None and None not in prev else None
            args = (rgb, row["instruction"], row["pose"], row["joints"], row["suction"], prev, row["tool_id"])
            if not elapsed:
                for _ in range(5):
                    policy.predict(*args)
                if policy.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            output = policy.predict(*args)
            elapsed.append((time.perf_counter()-started)*1000)
            tool = output["suction"][0] >= .5
            action = row["action"]
            if row.get("phase") == "ACTUATE":
                correct_feasibility.append((output["feasibility"][0] >= .5) == episode.metadata["attached_at_contact"])
            if episode.metadata["success"] is True and None not in action:
                motion = output["motion"][0]
                motion_error.append(1000 * math.dist(motion[:3], action[:3]))
                angles.append(math.degrees(abs(wrap(motion[3] - action[3]))))
                correct_suction.append(tool == bool(action[4]))
                if action[4] != row["suction"]:
                    correct_transition.append(tool == bool(action[4]))
            if i == 0 and "goal_image_xy" in output and "scene" in episode.metadata:
                scene = episode.metadata["scene"]
                goal = goal_from_image(*output["goal_image_xy"], output["goal_height_normalized"])
                goal_xy.append(1000 * math.dist(goal[:2], (scene["x"], scene["y"])))
                goal_height.append(1000*abs(goal[2]-TABLE_Z-scene["size"]))
    if not elapsed:
        raise ValueError("Benchmark split contains no RGB inputs")

    def average(values):
        return {"samples": len(values), "mean": float(np.mean(values)) if values else None}

    def percentiles(values):
        return {"samples": len(values), "median": float(np.median(values)) if values else None,
                "p95": float(np.quantile(values, .95)) if values else None}

    return {"device": str(policy.device), "latency_ms": percentiles(elapsed),
            "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if policy.device.type == "cuda" else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20 if policy.device.type == "cuda" else None,
            "motion_error_mm": percentiles(motion_error), "yaw_error_deg": percentiles(angles),
            "initial_goal_xy_error_mm": percentiles(goal_xy), "initial_goal_height_error_mm": percentiles(goal_height),
            "suction_accuracy": average(correct_suction), "suction_transition_accuracy": average(correct_transition),
            "feasibility_accuracy": average(correct_feasibility)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("Samples must be positive")
    if args.device == "cpu":
        torch.set_num_threads(4)
    policy = Policy(args.checkpoint, args.device)
    selected = [episode for episode in read_episodes(args.data) if episode.split == args.split]
    print(json.dumps({"split": args.split, "episodes": len(selected), **run(policy, selected, args.samples)}, indent=2))


if __name__ == "__main__":
    main()
