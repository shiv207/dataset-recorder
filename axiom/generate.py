"""Execute randomized single-block suction episodes in NVIDIA Isaac Sim."""

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import tempfile
import time
import traceback

from .import_dobot import ASSET_DIR
from .environment import GpuMemorySampler
from .isaac import CACHE, launch
from .kinematics import CUP_DROP, wrap
from .workspace import DROP_REGIONS, TABLE_Z

DEFAULT_DATASET = CACHE / "datasets" / "pick-v2"
ASSET = ASSET_DIR / "dobot_magician" / "dobot_magician.usda"


def sample_home(seed):
    import numpy as np

    rng = np.random.default_rng([seed, 818])
    return (rng.uniform(.200, .240), rng.choice((-1, 1))*rng.uniform(.125, .158),
            rng.uniform(.042, .078), 0.)


def relation_for(seed, selector):
    if selector in ("color", "paired") or (selector == "mixed" and seed % 2):
        return None
    return ("leftmost", "rightmost", "closest", "farthest")[(seed // 3) % 4]


def instruction_for(seed, color, destination=None, relation=None):
    target = f"the {color} block"
    if relation is not None:
        qualifier = {"closest": "block closest to the robot", "farthest": "block farthest from the robot"}
        target = f"the {qualifier.get(relation, relation + ' block')}"
    if destination is None:
        prompts = (f"Pick up {target}", f"Grab {target.replace('block', 'cube')}", f"Lift {target}")
    else:
        prompts = (f"Move {target} to the {destination} marked region",
                   f"Place {target.replace('block', 'cube')} in the {destination} zone",
                   f"Put {target} in the {destination} region")
    return prompts[seed % len(prompts)]


def execute(scene, spec, recorder, home=None, destination=None, *, retry_demo=False):
    """Use ground truth for selection and confirm the actual object rose and stayed attached."""
    if home is None:
        scene.reset(spec)
    else:
        scene.reset(spec, home=home)
    initial = scene.block_xyz().tolist()
    x, y, z = initial
    top = z + spec.size / 2
    grasp = (x, y, top + CUP_DROP + .0045, 0.0)
    above = (x, y, grasp[2] + .057, 0.0)
    lift = (x, y, grasp[2] + .068, 0.0)
    previous = scene.observation()[0]

    def move(target, phase, suction, step_size, hold):
        nonlocal previous
        origin = previous
        segments = max(1, math.ceil(math.dist(origin[:3], target[:3]) / step_size))
        for index in range(1, segments + hold):
            ratio = min(index / segments, 1.0)
            command = tuple(a + ratio * (b - a) for a, b in zip(origin, target))
            recorder(scene, command, suction, phase)
            scene.command(command, suction)
        previous = target

    move(above, "PRE_GRASP", False, .009, 3)
    if retry_demo:
        # A too-high initial approach cannot seal. Record the observed outcome and retreat.
        offset = .015 if retry_demo=="offset" else 0.
        short = (x, y-math.copysign(offset,y), grasp[2] + .014, 0.)
        move(short, "SHORT_APPROACH", False, .006, 3)
        move(short, "MISSED_SEAL", True, .006, 4)
        if scene.attached():
            raise RuntimeError("Unexpected seal at the diagnostic clearance")
        move(above, "RECOVER", False, .006, 3)
    move(grasp, "APPROACH", False, .006, 6)
    move(grasp, "ACTUATE", True, .006, 1)
    for _ in range(5):
        move(grasp, "VERIFY", True, .006, 1)
        if scene.attached():
            break
    attached_at_contact = scene.attached()
    if attached_at_contact:
        move(lift, "LIFT", True, .006, 6)
    else:
        move(above, "RECOVER", False, .006, 2)
    height_gain = float(scene.block_xyz()[2]) - z
    success = scene.attached() and height_gain >= .049
    placement_error = None
    if destination is not None and success:
        drop_x, drop_y = DROP_REGIONS[destination]
        transfer = drop_x, drop_y, lift[2], 0.0
        release = drop_x, drop_y, grasp[2] + .012, 0.0
        move(transfer, "TRANSPORT", True, .009, 3)
        move(release, "PLACE", True, .006, 5)
        move(release, "RELEASE", False, .006, 9)
        final = scene.block_xyz()
        placement_error = math.dist(final[:2], (drop_x, drop_y))
        success = (not scene.attached() and placement_error <= .012
                   and abs(float(final[2]) - TABLE_Z - spec.size/2) <= .005)
    return {"success": bool(success), "attached_at_contact": bool(attached_at_contact),
            "placement_error_m": placement_error,
            "lift_m": height_gain, "outcome": "COMPLETE" if success else "FAIL"}


def record_episode(scene, spec, root, seed, resolution, home=None, destination=None, selector="color", *, retry_demo=False):
    from PIL import Image

    from .data import validate_initial_rgb

    started = time.perf_counter()
    layout = seed // 2 if selector == "paired" else seed
    instruction = instruction_for(layout, spec.color, destination, spec.relation)
    scope = "multi" if spec.distractors else "single"
    task = f"{scope}_block_pickup" if destination is None else f"{scope}_block_place_{destination}"
    episode_id = f"sim-{seed:06d}"
    final_path = root / episode_id
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=root) as tmp:
        staging = Path(tmp)
        (staging / "frames").mkdir()
        rows = []

        def add(sim, target, suction, phase):
            pose, joints = sim.observation()
            step = len(rows)
            name = f"frames/{step:05d}.jpg"
            image = Image.fromarray(sim.rgb())
            if step == 0:
                try:
                    validate_initial_rgb(image, {"scene": asdict(spec), "episode_id": episode_id})
                except ValueError as exc:
                    raise RejectedView(str(exc)) from exc
            image.save(staging / name, quality=90)
            delta = [b - a for a, b in zip(pose, target)]
            delta[3] = wrap(delta[3])
            rows.append({"episode_id": episode_id, "step": step, "timestamp_s": step / sim.fps,
                         "image": name, "instruction": instruction, "pose": pose, "joints": joints,
                         "suction": sim.commanded_suction, "action": [*delta, int(suction)],
                         "tool_id": 0, "terminal": False, "task_id": task, "source": "synthetic",
                         "contact": bool(sim.suction_contact()), "attached": bool(sim.attached()),
                         "phase": phase})

        outcome = execute(scene, spec, add, home=home, destination=destination, retry_demo=retry_demo)
        rows[-1]["terminal"] = True
        meta = {**outcome, "schema_version": 1, "episode_id": episode_id, "seed": seed,
                "scene": asdict(spec), "fps": scene.fps, "sample_count": len(rows),
                "image_size": [resolution, resolution], "source": "synthetic", "task_id": task,
                "task_mode": "pickup" if destination is None else "placement", "destination": destination,
                "object_count": 1 + len(spec.distractors), "selector": selector,
                "initial_pose_m_rad": rows[0]["pose"], "random_home": home is not None,
                "elapsed_s": time.perf_counter() - started}
        if retry_demo:
            meta["retry_demo"] = retry_demo
        if selector == "paired":
            meta["layout_seed"] = layout
        with (staging / "data.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        with (staging / "metadata.json").open("w", encoding="utf-8") as out:
            json.dump(meta, out, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        staging.rename(final_path)
    print(json.dumps(meta), flush=True)
    return outcome["success"]


class RejectedView(ValueError):
    """A scene without a usable initial observation cannot enter the training set."""


def record_rejection(root, seed, reason, spec=None):
    rejection = {"seed": seed, "scene": asdict(spec) if spec is not None else None, "reason": reason}
    path = root / f"rejected-view-{seed:06d}.json"
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(rejection, allow_nan=False), encoding="utf-8")
    scratch.replace(path)
    print(json.dumps({"rejected_scene": rejection}), flush=True)


def attempt_episode(scene, spec, root, seed, resolution, home, destination=None, selector="color"):
    try:
        return record_episode(scene, spec, root, seed, resolution, home, destination, selector)
    except RejectedView as exc:
        record_rejection(root, seed, str(exc), spec)
        return False


def run(app, args):
    from .simulation import NoFreeLayout, SceneSpec, Tabletop

    scene = Tabletop(app, args.asset.resolve(), args.resolution, args.physics_hz, args.fps,
                     camera=not (args.check_kinematics or args.check_suction),
                     placement_regions=args.task == "placement", object_count=args.objects)
    if args.check_kinematics:
        scene.reset(SceneSpec.sample(args.seed))
        scene.check_kinematics([(.19, -.05, -.019, -.24), (.246, .05, .05, .33),
                                (.23, .06, .092, .02)])
        return
    if args.check_suction:
        normal = SceneSpec.sample(args.seed)
        for name, spec, expected in (("nominal", normal, True),
                                     ("heavy", replace(normal, mass=1.0), False),
                                     ("small seal", replace(normal, size=.016), False)):
            def diagnose(sim, target, suction, phase):
                if suction:
                    print(phase, "target", target, "measured", sim.observation()[0],
                          "block", sim.block_xyz(), "feasible seal", sim.suction_contact(),
                          "native", sim.gripper.get_surface_gripper_status(),
                          sim.gripper.get_gripped_objects(), flush=True)

            outcome = execute(scene, spec, diagnose)
            print(name, outcome, flush=True)
            if outcome["success"] != expected or outcome["attached_at_contact"] != expected:
                raise RuntimeError(f"Unexpected suction behavior for {name}")
            if expected:
                lifted, _ = scene.observation()
                for _ in range(14):
                    scene.command(lifted, False)
                resting_height = float(scene.block_xyz()[2]) - TABLE_Z
                print(f"release: attached={scene.attached()} block_center_above_table_m={resting_height:.4f}",
                      flush=True)
                if scene.attached() or abs(resting_height - spec.size / 2) > .004:
                    raise RuntimeError("Released block did not settle on the tabletop")
                second = execute(scene, spec, lambda *_: None)
                if not second["success"] or not scene.check_breakaway():
                    raise RuntimeError("Native suction constraint did not detach under a 40 N overload")
                print("overload: native attachment released under a 40 N downward force", flush=True)
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    previous = sorted(root.glob("sim-*/metadata.json"))
    rejected = sorted(root.glob("rejected-view-*.json"))
    if (previous or rejected) and not args.resume:
        raise ValueError(f"{root} already has episodes. Use --resume to continue it.")
    published = [json.loads(path.read_text(encoding="utf-8")) for path in previous]
    if any(m["fps"] != args.fps or m["image_size"] != [args.resolution] * 2 for m in published):
        raise ValueError("Resume requires the same image size and recording rate")
    if any(m.get("random_home", False) != args.random_home for m in published):
        raise ValueError("Resume requires the same initial-pose randomization")
    if any(m.get("task_mode", "pickup") != args.task for m in published):
        raise ValueError("Resume requires the same task family")
    if any(m.get("object_count", 1) != args.objects or m.get("selector", "color") != args.selector for m in published):
        raise ValueError("Resume requires the same object count and selector")
    seeds = {m["seed"] for m in published}
    seeds.update(json.loads(path.read_bytes())["seed"] for path in rejected)
    success = sum(m["success"] for m in published)
    seed = args.seed
    attempted = 0

    if args.selector == "paired":
        if any(m["layout_seed"] < args.seed or m["layout_seed"] >= args.seed + args.episodes // 2
               for m in published):
            raise ValueError("Resume requires the original layout range or an extension of it")
        for layout in range(args.seed, args.seed + args.episodes // 2):
            spec = SceneSpec.sample(layout, 2)
            home = sample_home(layout) if args.random_home else None
            for index in range(2):
                key = 2 * layout + index
                if key not in seeds:
                    record_episode(scene, spec.retarget(index), root, key, args.resolution,
                                   home, selector="paired")
        return
    while success < args.episodes and attempted < args.max_attempts:
        if seed not in seeds:
            attempted += 1
            try:
                spec = SceneSpec.sample(seed, args.objects, relation_for(seed, args.selector))
            except NoFreeLayout as exc:
                record_rejection(root, seed, str(exc))
            else:
                home = sample_home(seed) if args.random_home else None
                destination = tuple(DROP_REGIONS)[(seed // 3) % 2] if args.task == "placement" else None
                success += attempt_episode(scene, spec, root, seed, args.resolution, home,
                                           destination=destination, selector=args.selector)
        seed += 1
    negative_base = 10_000_000 + args.seed
    for seed in range(negative_base, negative_base + args.negative_trials):
        if seed not in seeds:
            try:
                spec = SceneSpec.sample(seed, args.objects, relation_for(seed, args.selector))
            except NoFreeLayout as exc:
                record_rejection(root, seed, str(exc))
                continue
            spec = replace(spec, size=.017) if seed % 2 else replace(spec, mass=1.0)
            home = sample_home(seed) if args.random_home else None
            destination = tuple(DROP_REGIONS)[(seed // 3) % 2] if args.task == "placement" else None
            if attempt_episode(scene, spec, root, seed, args.resolution, home,
                               destination=destination, selector=args.selector):
                raise RuntimeError(f"Expected physics rejection case {seed} to fail")
    print(f"AXIOM {success} verified successes, {attempted} new attempts in {root}", flush=True)
    if success < args.episodes:
        raise RuntimeError(f"Attempt budget exhausted before reaching {args.episodes} successes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=ASSET)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-attempts", type=int, default=30)
    parser.add_argument("--negative-trials", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--physics-hz", type=int, default=120)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--random-home", action="store_true", help="Vary the robot's starting configuration")
    parser.add_argument("--task", choices=("pickup", "placement"), default="pickup")
    parser.add_argument("--objects", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--selector", choices=("color", "spatial", "mixed", "paired"), default="color")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-kinematics", action="store_true")
    mode.add_argument("--check-suction", action="store_true")
    args, _ = parser.parse_known_args()
    if args.selector == "paired" and (args.objects != 2 or args.episodes % 2 or args.negative_trials
                                      or args.task != "pickup" or args.output == DEFAULT_DATASET):
        parser.error("Paired pickups require two objects, even episodes, a separate output and no negatives")
    if not args.asset.is_file():
        parser.error(f"Missing imported USD {args.asset}. Run axiom.import_dobot first.")
    if min(args.episodes, args.max_attempts, args.resolution) <= 0 or min(args.seed, args.negative_trials) < 0:
        parser.error("Episode count, attempt count and resolution must be positive and seed nonnegative")
    if args.task == "placement" and args.output == DEFAULT_DATASET:
        parser.error("Select a separate --output directory for placement episodes")
    if args.selector != "color" and args.objects < 2:
        parser.error("Spatial instructions require multiple objects")
    if args.objects > 1 and (args.check_kinematics or args.check_suction):
        parser.error("Component checks use the single-object fixture")
    app = None
    try:
        with GpuMemorySampler() as memory:
            app = launch(args.resolution, render=not (args.check_kinematics or args.check_suction))
            run(app, args)
    except BaseException:
        traceback.print_exc()
        if app is not None:
            app.close(exit_code=1)
        raise
    print(f"AXIOM sampled total adapter peak MiB: {memory.peak}", flush=True)
    app.close()


if __name__ == "__main__":
    main()
