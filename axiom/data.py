"""Read recorder-v1 and AXIOM episode shards as a common SI action-chunk schema."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .kinematics import wrap
from .workspace import DESTINATIONS, goal_training_label


@dataclass
class Episode:
    folder: Path
    metadata: dict
    rows: list
    split: str
    fingerprint: str


def physical_pose(values):
    return [*(value * .001 for value in values[:3]), wrap(math.radians(values[3]))]


def relative_action(pose, target, suction):
    if target is None:
        return [None, None, None, None, suction]
    delta = [target[i] - pose[i] for i in range(4)]
    delta[3] = wrap(delta[3])
    return [*delta, suction]


def real_row(row, episode_id, count, task, next_row=None, fps=10):
    state, action = row["state"], row["action"]
    pose = physical_pose(state["end_effector_pose"])
    joints = state["joint_angles"]
    target = action["target_pose"]
    suction = action["suction_on"]
    if next_row is not None and 0 < next_row["t_s"] - row["t_s"] <= 1.5 / fps:
        following = next_row["action"]
        cutoff = max(value for value in (row.get("camera_t_s"), row.get("robot_t_s"), row["t_s"])
                     if value is not None)
        for timestamp, field in (("motion_t_s", "target_pose"), ("suction_t_s", "suction_on")):
            accepted_at = following.get(timestamp)
            if accepted_at is not None and cutoff < accepted_at <= next_row["t_s"]:
                if field == "target_pose":
                    target = following[field]
                else:
                    suction = following[field]
    return {"episode_id": episode_id, "step": row["frame_index"], "timestamp_s": row["t_s"],
            "image": row["image"], "instruction": row["instruction"], "pose": pose,
            "joints": None if joints is None else list(map(math.radians, joints)),
            "suction": state["suction_on"],
            "action": relative_action(pose, None if target is None else physical_pose(target), suction),
            "tool_id": 0, "terminal": row["frame_index"] == count - 1, "task_id": task,
            "source": "real", "contact": None, "attached": None}


def read_episodes(roots):
    episodes = []
    seen = set()
    for root in roots:
        root = Path(root).resolve()
        paths = sorted({*root.rglob("sim-*/metadata.json"), *root.rglob("episode_*/metadata.json")})
        if not paths:
            raise ValueError(f"No published episodes under {root}")
        for path in paths:
            meta_bytes = path.read_bytes()
            metadata = json.loads(meta_bytes)
            row_bytes = path.with_name("data.jsonl").read_bytes()
            rows = [json.loads(line) for line in row_bytes.splitlines()]
            if metadata.get("source") == "synthetic":
                group = ("synthetic", metadata["seed"])
                bucket = metadata.get("layout_seed", metadata["seed"]) % 10
            elif metadata.get("source") == "hardware" and metadata["tool_type"] == "vacuum_suction_cup":
                group = ("real", hashlib.sha256(row_bytes).hexdigest())
                bucket = int(group[1][:8], 16) % 10
                rows = [real_row(row, f"real-{group[1][:16]}", len(rows), path.parent.parent.name,
                                 rows[i+1] if i+1 < len(rows) else None, metadata["target_fps"])
                        for i, row in enumerate(rows)]
            else:
                raise ValueError(f"Unsupported source or tool in {path}")
            if group in seen:
                raise ValueError(f"Duplicate episode or scene seed {group} in {path}")
            seen.add(group)
            split = "test" if bucket == 9 else "validation" if bucket == 8 else "train"
            source_version = b"real-aligned-v2\0" if group[0] == "real" else b""
            fingerprint = hashlib.sha256(source_version + meta_bytes + b"\0" + row_bytes).hexdigest()
            episodes.append(Episode(path.parent, metadata, rows, split, fingerprint))
    return episodes


def image_path(episode, row):
    path = Path(row["image"])
    if path.is_absolute() or ".." in path.parts or path.parent != Path("frames"):
        raise ValueError(f"Invalid frame path {path}")
    return episode.folder / path


def validate_initial_rgb(image, metadata):
    """Require the projected synthetic target to be in-frame and visible at reset."""
    color = metadata["scene"]["color"]
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    r, g, b = np.moveaxis(rgb, -1, 0)
    if color == "yellow":
        pixels = (r-b > 28) & (g-b > 28)
    else:
        channel = {"red": r-g, "green": g-r, "blue": b-r}[color]
        cross = {"red": r-b, "green": g-b, "blue": b-g}[color]
        pixels = (channel > 28) & (cross > 20)
    expected = goal_training_label(metadata["scene"])
    xx = np.linspace(-1, 1, image.width)
    yy = np.linspace(-1, 1, image.height)
    nearby = (xx[None]-expected[0])**2 + (yy[:, None]-expected[1])**2 <= .13**2
    required_pixels = max(3, round(18 * image.width * image.height / 256**2))
    if (pixels & nearby).sum() < required_pixels:
        raise ValueError(f"Target appears outside the calibrated image region for {metadata['episode_id']}")


def paired_layouts(episodes):
    """Require both instructions, one physical layout and a common split."""
    from .generate import instruction_for
    layouts = {}
    for ep in episodes:
        meta = ep.metadata
        if meta.get("selector") == "paired":
            layouts.setdefault(meta["layout_seed"], []).append(ep)
    for seed, pair in layouts.items():
        if len(pair) != 2 or pair[0].split != pair[1].split:
            raise ValueError(f"Incomplete or split pair {seed}")
        scenes = []
        colors = set()
        for ep in pair:
            scene = ep.metadata["scene"].copy()
            other, = scene.pop("distractors")
            block = {k: scene.pop(k) for k in other}
            colors.add(block["color"])
            scenes.append((scene, sorted([block, other], key=lambda b: b["color"])))
            instruction = instruction_for(seed, block["color"])
            if any(row["instruction"] != instruction for row in ep.rows):
                raise ValueError(f"Incorrect paired instruction in {ep.folder}")
        if len(colors) != 2 or scenes[0] != scenes[1] or not np.allclose(
                pair[0].rows[0]["pose"], pair[1].rows[0]["pose"], atol=.0001):
            raise ValueError(f"Layout or robot reset mismatch for pair {seed}")
    return layouts


def validate(episodes):
    report = Counter()
    pairs = paired_layouts(episodes)
    if pairs:
        report["paired_layouts"] = len(pairs)
        report["both_successful"] = sum(all(ep.metadata["success"] for ep in pair) for pair in pairs.values())
    for episode in episodes:
        rows, meta = episode.rows, episode.metadata
        if not rows or len(rows) != meta["sample_count"]:
            raise ValueError(f"Row count differs from metadata in {episode.folder}")
        previous = -math.inf
        frames = set()
        for step, row in enumerate(rows):
            if (row["step"] != step or row["terminal"] != (step == len(rows) - 1)
                    or row["episode_id"] != rows[0]["episode_id"]):
                raise ValueError(f"Invalid step, episode ID or terminal flag in {episode.folder}")
            now = row["timestamp_s"]
            if not math.isfinite(now) or now <= previous:
                raise ValueError(f"Non-increasing timestamp in {episode.folder}")
            fps = meta.get("fps", meta.get("target_fps"))
            if step and row["source"] == "synthetic" and abs(now - previous - 1/fps) > 1e-6:
                raise ValueError(f"Uneven synthetic timestep in {episode.folder}")
            report["gaps"] += step > 0 and now - previous > 1.5/fps
            previous = now
            if (len(row["pose"]) != 4 or not all(map(math.isfinite, row["pose"]))
                    or len(row["action"]) != 5 or row["action"][-1] not in (None, False, True)
                    or any(value is not None and not math.isfinite(value) for value in row["action"][:4])):
                raise ValueError(f"Invalid observation or action in {episode.folder}")
            if row["image"]:
                filename = image_path(episode, row)
                if filename in frames:
                    raise ValueError(f"Repeated frame {filename}")
                frames.add(filename)
                with Image.open(filename) as image:
                    image.load()
                    if list(image.size) != meta["image_size"] or image.mode != "RGB":
                        raise ValueError(f"Invalid RGB dimensions in {filename}")
                    if step == 0 and row["source"] == "synthetic":
                        validate_initial_rgb(image, meta)
            report["rows"] += 1
        report["frames"] += len(frames)
        report[episode.split] += 1
        report["successful"] += meta["success"] is True
        report["failed"] += meta["success"] is False
        report["unlabeled"] += meta["success"] is None
    return dict(report)


def tokens(instruction):
    return re.findall(r"[a-z0-9]+", instruction.lower())


def encode(instruction, vocabulary, max_tokens=24):
    ids = [vocabulary.get(word, 1) for word in tokens(instruction)[:max_tokens]] or [1]
    return np.array(ids + [0] * (max_tokens - len(ids)), dtype=np.int64)


def training_stats(episodes, real_step_envelope=None):
    rows = [row for ep in episodes if ep.split == "train" and ep.metadata["success"] is True
            for row in ep.rows if row["image"] and None not in row["action"]]
    if not rows:
        raise ValueError("Training split has no successful RGB demonstrations with complete commands")
    vector = np.asarray([limit_cartesian_step(row["action"], real_step_envelope)[:4]
                         if row["source"] == "real" else row["action"][:4] for row in rows], dtype=np.float32)
    vocabulary = {word: i + 2 for i, word in enumerate(sorted({word for row in rows
                                                               for word in tokens(row["instruction"])}))}
    return {"mean": vector.mean(0).tolist(), "std": vector.std(0).clip(.001).tolist(),
            "vocabulary": vocabulary}


def state_vector(pose, joints, suction, previous_action):
    x, y, z, yaw = pose
    return np.array([x/.3, y/.2, z/.15, math.sin(yaw), math.cos(yaw),
                     *(joints if joints is not None else (0.,)*4), float(joints is not None),
                     float(bool(suction)), *previous_action], dtype=np.float32)


def limit_cartesian_step(action, envelope):
    """Map a legacy queued target to a bounded Cartesian servo step without changing direction."""
    if envelope is None or any(value is None for value in action[:4]):
        return action
    distance = math.hypot(*action[:3])
    scale = min(1., envelope[0] / max(distance, 1e-12))
    yaw = max(-envelope[1], min(envelope[1], action[3]))
    return [*(value * scale for value in action[:3]), yaw, action[4]]


class ActionChunks:
    def __init__(self, episodes, split, stats, horizon, resolution, real_step_envelope=None):
        self.horizon, self.resolution, self.stats = horizon, resolution, stats
        self.real_step_envelope = real_step_envelope
        self.mean = np.array(stats["mean"], dtype=np.float32)
        self.std = np.array(stats["std"], dtype=np.float32)
        self.index = [(ep, step) for ep in episodes if ep.split == split
                      and ep.metadata["success"] is not None
                      for step, row in enumerate(ep.rows) if row["image"] and
                      (ep.metadata["success"] or row.get("phase") in ("ACTUATE", "VERIFY"))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        ep, start = self.index[index]
        row = ep.rows[start]
        with Image.open(image_path(ep, row)) as image:
            rgb = np.array(image.convert("RGB").resize((self.resolution, self.resolution),
                                                       Image.Resampling.BILINEAR)).transpose(2, 0, 1)
        motion = np.zeros((self.horizon, 4), dtype=np.float32)
        labels = np.zeros((self.horizon, 3), dtype=np.float32)
        masks = np.zeros((self.horizon, 4), dtype=bool)
        tool_weights = np.ones(self.horizon, dtype=np.float32)
        fps = ep.metadata.get("fps", ep.metadata.get("target_fps"))
        envelope = self.real_step_envelope if row["source"] == "real" else None
        previous_action = np.zeros(5, dtype=np.float32)
        if start and row["timestamp_s"] - ep.rows[start - 1]["timestamp_s"] <= 1.5 / fps:
            prev = limit_cartesian_step(ep.rows[start - 1]["action"], envelope)
            if None not in prev:
                previous_action[:4] = (np.asarray(prev[:4], dtype=np.float32) - self.mean) / self.std
                previous_action[4] = prev[4]
        for offset, item in enumerate(ep.rows[start:start + self.horizon]):
            step = start + offset
            if offset and item["timestamp_s"] - ep.rows[step - 1]["timestamp_s"] > 1.5/fps:
                break
            action = limit_cartesian_step(item["action"], envelope)
            if None not in action[:4]:
                motion[offset] = (np.array(action[:4], dtype=np.float32) - self.mean) / self.std
                masks[offset, 0] = ep.metadata["success"] is True
            if action[4] is not None:
                labels[offset, 0] = action[4]
                masks[offset, 1] = ep.metadata["success"] is True
                tool_weights[offset] = 4.0 if action[4] != item["suction"] else 1.0
            if item.get("phase") == "ACTUATE" and None not in action:
                labels[offset, 1] = ep.metadata["attached_at_contact"]
                masks[offset, 2] = True
            if step + 1 < len(ep.rows) and ep.rows[step + 1]["attached"] is not None:
                labels[offset, 2] = ep.rows[step + 1]["attached"]
                masks[offset, 3] = None not in action
        goal = np.zeros(5, dtype=np.float32)
        goal[4] = DESTINATIONS.index(ep.metadata.get("destination")) if row["source"] == "synthetic" else -1
        if row.get("phase") == "PRE_GRASP" and ep.metadata.get("scene") is not None:
            goal[:3] = goal_training_label(ep.metadata["scene"])
            goal[3] = 1
        return (rgb, encode(row["instruction"], self.stats["vocabulary"]),
                state_vector(row["pose"], row["joints"], row["suction"], previous_action),
                row["tool_id"], motion, labels, masks, tool_weights, goal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--no-ros-env", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    print(json.dumps(validate(read_episodes(args.roots)), indent=2))


if __name__ == "__main__":
    main()
