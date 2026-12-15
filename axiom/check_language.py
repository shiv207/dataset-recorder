"""Compare both commands on exactly the same held-out image and proprioception."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from .data import image_path, paired_layouts, read_episodes
from .policy import Policy
from .workspace import goal_from_image


def evaluate(policy, episodes, split):
    results = []
    for seed, pair in paired_layouts(episodes).items():
        if pair[0].split != split:
            continue
        row = pair[0].rows[0]
        with Image.open(image_path(pair[0], row)) as image:
            rgb = np.asarray(image.convert("RGB"))
        scenes = [e.metadata["scene"] for e in pair]
        centers = np.array([[s["x"], s["y"]] for s in scenes])
        predictions = []
        for index, ep in enumerate(pair):
            instruction = ep.rows[0]["instruction"]
            pred = policy.predict(rgb, instruction, row["pose"], row["joints"], row["suction"])
            goal = goal_from_image(*pred["goal_image_xy"], pred["goal_height_normalized"])
            distance = np.linalg.norm(centers - goal[:2], axis=1)
            motion = np.array(pred["motion"])[:, :3]
            expert = [np.array([r["action"][:3] for r in e.rows[:len(motion)]]) for e in pair]
            errors = [np.linalg.norm(motion - a) for a in expert]
            predictions.append(dict(instruction=instruction, target_correct=int(distance.argmin()) == index,
                                    xy_mm=float(distance[index]*1000),
                                    closer_action_chunk=int(np.argmin(errors)) == index))
        results.append(dict(layout=seed, predictions=predictions))
    if not results:
        raise ValueError("No paired layouts for requested split")
    summary = dict(layouts=len(results), split=split)
    for key in ("target_correct", "closer_action_chunk"):
        summary[key] = sum(p[key] for r in results for p in r["predictions"])
        summary["both_" + key] = sum(all(p[key] for p in r["predictions"]) for r in results)
    return dict(**summary, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    print(json.dumps(evaluate(Policy(args.checkpoint, "cuda"), read_episodes([args.data]), args.split), indent=2))


if __name__ == "__main__":
    main()
