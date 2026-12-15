"""Closed-loop simulation on scene seeds disjoint from generated demonstrations."""

import argparse
from base64 import b64encode
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import traceback

import numpy as np

from .generate import ASSET, DEFAULT_DATASET, instruction_for, relation_for, sample_home
from .isaac import CACHE, ROOT, launch
from .kinematics import CUP_DROP, ik, wrap
from .workspace import DROP_REGIONS, goal_from_image
from . import domains


def bounded_target(pose, delta, min_z, max_speed_step=.022):
    """Simulation guard for model regression outliers and unreachable flange targets."""
    if not all(map(math.isfinite, (*pose, *delta))):
        raise ValueError("Nonfinite model action")
    xyz = np.asarray(delta[:3], dtype=float)
    xyz *= min(1., max_speed_step / max(np.linalg.norm(xyz), 1e-12))
    heading = wrap(pose[3] + float(np.clip(delta[3], -.13, .13)))
    target = (*np.clip(np.asarray(pose[:3]) + xyz, [.170, -.170, min_z], [.305, .170, .115]).tolist(), heading)
    for ratio in (1., .5, .25, .125):
        candidate = tuple(a + ratio*(b-a) for a, b in zip(pose[:3], target[:3])) + (heading,)
        try:
            ik(candidate)
        except ValueError:
            continue
        return candidate
    raise ValueError("No reachable action within the simulation envelope")


def predict(worker, rgb, **observation):
    request = {"rgb": b64encode(rgb.tobytes()).decode("ascii"), "shape": list(rgb.shape), **observation}
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(f"AXIOM policy sidecar exited with code {worker.poll()}")
    return json.loads(line)


def rollout(sim, worker, spec, seed, budget, table_z, control, process_rgb, random_home, destination,
            explore=False, policy=None, clearance_mm=4.5, shared_reset=None, remember_target=False,
            capture=None, exploration_draw=None, preview=None, bracket=False, wam=False, short_seal=False,
            rephrase=False):
    recaptured = False
    adaptation = None
    remembered = None
    if capture is not None:
        from PIL import Image
        capture.mkdir(parents=True, exist_ok=False)
        frames = []
    residual = None
    if random_home:
        sim.reset(spec, home=sample_home(seed))
    else:
        sim.reset(spec)
    instruction = instruction_for(seed, spec.color, destination, spec.relation)
    if rephrase:
        instruction = (f"Grab the {spec.color} block", f"Lift the {spec.color} cube",
                       f"Pick up the {spec.color} cube")[seed%3]
    initial = sim.block_xyz().copy()
    object_centres = [body.get_world_poses()[0].numpy()[0, :2] for body in sim.block_bodies]
    previous, held, rejected = None, 0, 0
    goal = None
    phase, waiting = 0, 0
    intended_destination = None
    placed_wait = 0
    inference_times = []
    attached_ever = False
    suction_steps = 0
    best_seal_error = None
    first_suction_xy = None
    maximum_lift = 0.
    trace = []
    fault_ticks = 0
    for step in range(budget):
        pose, joints = sim.observation()
        if control == "chunk" or goal is None:
            if step == 0 or not remember_target or (wam and step%8==0):
                raw = sim.rgb()
                if sim.environment:
                    raw = domains.camera_effects(raw, sim.environment, seed)
                    if bracket and domains.saturated(raw):
                        # Repeat at a lower sensor gain from the same stationary pose.
                        lower = dict(sim.environment, exposure=sim.environment["exposure"]*.76)
                        raw = domains.camera_effects(sim.rgb(), lower, seed+10000000)
                        recaptured = True
                if step == 0 and preview is not None:
                    from PIL import Image
                    preview.parent.mkdir(exist_ok=True, parents=True)
                    Image.fromarray(raw).save(preview)
                try:
                    rgb = process_rgb(raw)
                except ValueError as exc:
                    if not sim.environment and not wam:
                        raise
                    return dict(seed=seed, instruction=instruction, target_color=spec.color,
                                success=False, attached=False, target_identified=False,
                                calibration_error=str(exc), steps=0, lift_m=0., rejected_actions=0)
            observation = (rgb, pose, joints)
            if step == 0 and shared_reset is not None:
                if not shared_reset:
                    shared_reset.append(observation)
                observation = shared_reset[0]
            rgb, observed_pose, observed_joints = observation
            prediction = predict(worker, rgb, instruction=instruction, pose=observed_pose, joints=observed_joints,
                                 suction=sim.commanded_suction, previous=previous,
                                 **({"exploration_draw": exploration_draw} if exploration_draw is not None else {}))
            if step == 0:
                adaptation = prediction.get("adaptation")
                remembered = prediction.get("remembered_target")
            inference_times.append(prediction["inference_ms"])
        if control == "chunk":
            delta = prediction["motion"][0]
            suction = prediction["suction"][0] >= .5
        else:
            if goal is None:
                if "goal_image_xy" not in prediction:
                    raise ValueError("The checkpoint has no trained grasp-point head")
                goal = goal_from_image(*prediction["goal_image_xy"], prediction["goal_height_normalized"])
                if explore or policy is not None:
                    from .residual import propose
                    goal, residual = propose(goal, seed, explore, policy)
                if destination is not None:
                    if "destination" not in prediction:
                        raise ValueError("Placement requires a trained destination head")
                    intended_destination = prediction["destination"]
            x, y, top = goal
            grasp = top + CUP_DROP + clearance_mm / 1000
            heights = (grasp + .057, grasp, grasp, grasp + .073, grasp + .073, grasp + .012, grasp + .012)
            transport = DROP_REGIONS.get(intended_destination)
            waypoint_xy = transport if phase >= 4 else (x, y)
            waypoint = (*waypoint_xy, heights[phase], 0.0)
            if (phase < 2 or (phase in (3, 4, 5) and transport is not None)) and math.dist(waypoint[:3], pose[:3]) <= .004:
                phase += 1
            elif phase == 2:
                waiting += 1
                if waiting >= 5:
                    phase = 3
            if phase == 6:
                placed_wait += 1
            target_x, target_y = transport if phase >= 4 else (x, y)
            delta = [target_x - pose[0], target_y - pose[1], heights[phase] - pose[2], wrap(-pose[3])]
            suction = 2 <= phase < 6
        try:
            target = bounded_target(pose, delta, table_z + CUP_DROP + .006,
                                    max_speed_step=.009 if control == "goal" else .022)
        except ValueError:
            rejected += 1
            break
        previous = [*(b-a for a, b in zip(pose[:3], target[:3])), wrap(target[3]-pose[3]), int(suction)]
        applied = target
        if short_seal and fault_ticks < 2:
            # Simulated vertical travel stop. Only the plant sees the true surface.
            minimum = table_z + spec.size + CUP_DROP + .015
            applied = (*target[:2],max(minimum,target[2]),target[3])
            fault_ticks += int(suction)
        sim.command(applied, suction)
        if suction:
            suction_steps += 1
            actual, _ = sim.observation()
            if first_suction_xy is None:
                first_suction_xy = actual[:2]
            error = math.dist(actual[:2], initial[:2])
            best_seal_error = error if best_seal_error is None else min(best_seal_error, error)
        attached = sim.attached()
        attached_ever |= attached
        height = float(sim.block_xyz()[2] - initial[2])
        if control == "chunk":
            trace.append([step, round(1000*(pose[2]-CUP_DROP-table_z-spec.size), 2),
                          round(delta[2]*1000, 2), int(suction), int(attached), round(height*1000, 2)])
        if capture is not None:
            Image.fromarray(sim.rgb()).save(capture / f"{step:03d}.jpg", quality=94)
            frames.append(dict(step=step, suction=suction, attached=attached, height_m=height))
        if attached:
            maximum_lift = max(maximum_lift, height)
        held = held + 1 if attached and height >= .049 else 0
        if (destination is None and held == 3) or placed_wait >= 9:
            break
    final = sim.block_xyz()
    if capture is not None:
        (capture / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    success = held >= 3
    placement_error = None
    if destination is not None:
        placement_error = math.dist(final[:2], DROP_REGIONS[destination])
        success = (maximum_lift >= .049 and placement_error <= .012 and not sim.attached()
                   and abs(float(final[2]) - table_z - spec.size/2) <= .005)
    selected = None
    if len(object_centres) > 1:
        point = goal[:2] if goal is not None else first_suction_xy
        selected = point is not None and min(range(len(object_centres)),
                                              key=lambda i: math.dist(point, object_centres[i])) == 0
    extra = (dict(retry=prediction["retry"],peak_mib=prediction["peak_mib"],fault_ticks=fault_ticks,
                  initial_inference_ms=inference_times[0]) if wam else {})
    return {**extra,"seed": seed, "instruction": instruction, "success": success, "attached": attached_ever,
            "trace": trace, "block_size_m": float(spec.size), "recaptured": recaptured,
            "adaptation": adaptation, "remembered_target": remembered,
            "lift_m": maximum_lift, "steps": step + 1, "requested_destination": destination,
            "predicted_destination": intended_destination, "placement_error_m": placement_error,
            "target_identified": selected, "relation": spec.relation, "target_color": spec.color,
            "predicted_goal_m": goal, "residual": residual,
            "goal_xy_error_m": math.dist(goal[:2], initial[:2]) if goal is not None else None,
            "goal_z_error_m": goal[2] - (float(initial[2]) + spec.size / 2) if goal is not None else None,
            "suction_steps": suction_steps, "min_suction_xy_error_m": best_seal_error,
            "position_m": [spec.x, spec.y], "object_yaw_rad": spec.yaw,
            "rejected_actions": rejected, "median_inference_ms": statistics.median(inference_times)}


def run(app, args):
    from .calibration import rectify
    from functools import partial
    calibrate = partial(rectify, faint=args.faint_markers)
    from .simulation import NoFreeLayout, SceneSpec, TABLE_Z, Tabletop

    markers = args.camera_mount == "fiducial"
    sim = Tabletop(app, args.asset.resolve(), args.resolution, camera_markers=markers,
                   placement_regions=args.task == "placement", object_count=args.objects)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    service = "projects.Axiom.service" if args.wam else "axiom.policy_service"
    worker = subprocess.Popen([str(args.policy_python.resolve()), "-u", "-m", service,
                               "--checkpoint", str(args.checkpoint.resolve()), "--device", args.policy_device], cwd=ROOT,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env)
    try:
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError("AXIOM policy worker failed to start")
        ready = json.loads(line)
        if not ready.get("ready"):
            raise RuntimeError("AXIOM policy worker failed to start")
        remember_target = ready.get("remember_target", False)
        if remember_target and (args.control != "chunk" or args.task != "pickup"):
            raise ValueError("The remembered target decoder requires chunk pickup evaluation")
        used = args.used_seeds | set(ready["seen_simulation_seeds"])
        reports = []
        rejected_layouts = []
        for seed in range(args.seed, args.seed + 3 * args.trials):
            if seed in used:
                raise ValueError(f"Evaluation scene {seed} overlaps with the demonstration dataset")
            try:
                spec = SceneSpec.sample(seed, args.objects, relation_for(seed, args.selector))
            except NoFreeLayout:
                rejected_layouts.append(seed)
                continue
            if args.camera_mount == "fixed":
                spec = replace(spec, camera_dx=0., camera_dy=0., camera_yaw=0.)
            if args.domain:
                spec, sim.environment = domains.sample(spec, seed, args.domain, args.lighting_pool)
            destination = tuple(DROP_REGIONS)[(seed // 3) % 2] if args.task == "placement" else None
            paired = args.selector == "paired"
            shared_reset = [] if paired else None
            for target in (spec, spec.retarget(1)) if paired else (spec,):
                capture = None
                if len(reports) < args.capture_trials:
                    capture = args.report.with_suffix(".frames") / f"{len(reports):03d}"
                report = rollout(sim, worker, target, seed, args.budget, TABLE_Z, args.control,
                                 calibrate if markers else _unchanged, args.random_home, destination,
                                 args.explore, args.policy, args.clearance_mm, shared_reset, remember_target,
                                 capture, args.seed + len(reports) if args.learn_domain else None,
                                 args.report.with_suffix(".views") / f"{seed}.png" if args.domain else None,
                                 args.bracket,args.wam,args.short_seal,args.rephrase)
                report["environment"] = sim.environment
                reports.append(report)
                print(json.dumps(report), flush=True)
            if len(reports) == args.trials:
                break
        if len(reports) != args.trials:
            raise RuntimeError("Too many invalid scene layouts to reach the benchmark quota")
        summary = {"control": args.control, "policy_device": args.policy_device, "remember_target": remember_target,
                   "camera_mount": args.camera_mount, "task": args.task, "trials": args.trials,
                   "objects": args.objects, "selector": args.selector, "rejected_layouts": rejected_layouts,
                   "random_home": args.random_home, "clearance_mm": args.clearance_mm,
                   "successes": sum(r["success"] for r in reports),
                   "attached": sum(r["attached"] for r in reports),
                   "target_identified": sum(r["target_identified"] is True for r in reports) if args.objects > 1 else None,
                   "rollouts": reports}
        if args.selector == "paired":
            summary["layouts"] = len(reports) // 2
            for key in ("success", "target_identified"):
                summary["both_" + key] = sum(a[key] and b[key] for a, b in zip(reports[::2], reports[1::2]))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "rollouts"}), flush=True)
    finally:
        worker.stdin.close()
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.terminate()
            worker.wait(timeout=5)


def _unchanged(rgb):
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", default=[DEFAULT_DATASET])
    parser.add_argument("--policy-python", type=Path, default=CACHE / "train/Scripts/python.exe")
    parser.add_argument("--policy-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--asset", type=Path, default=ASSET)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--capture-trials", type=int, default=0, help="Save post-action RGB and telemetry for the first N trials")
    parser.add_argument("--seed", type=int, default=300_000)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--control", choices=("chunk", "goal"), default="chunk")
    parser.add_argument("--camera-mount", choices=("randomized", "fixed", "fiducial"), default="randomized")
    parser.add_argument("--task", choices=("pickup", "placement"), default="pickup")
    parser.add_argument("--objects", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--domain", choices=tuple(domains.PALETTES))
    parser.add_argument("--learn-domain", action="store_true")
    parser.add_argument("--faint-markers", action="store_true")
    parser.add_argument("--bracket", action="store_true")
    parser.add_argument("--wam", action="store_true", help="Use the independent World Action Model worker")
    parser.add_argument("--short-seal", action="store_true", help="Simulate a temporary vertical travel stop")
    parser.add_argument("--rephrase", action="store_true", help="Held-out combinations of known words")
    parser.add_argument("--lighting-replay", type=Path)
    parser.add_argument("--selector", choices=("color", "spatial", "mixed", "paired"), default="color")
    parser.add_argument("--random-home", action="store_true")
    parser.add_argument("--clearance-mm", type=float, choices=(3., 4.5), default=4.5)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--report", type=Path, default=CACHE / "evaluation.json")
    parser.add_argument("--no-ros-env", action="store_true", help=argparse.SUPPRESS)
    correction = parser.add_mutually_exclusive_group()
    correction.add_argument("--explore", action="store_true")
    correction.add_argument("--residual", type=Path)
    args = parser.parse_args()
    if args.rephrase and (args.task!="pickup" or args.selector!="color"):
        parser.error("Rephrasing is for colour pickup requests only")
    args.lighting_pool = None
    if args.lighting_replay:
        if not args.learn_domain:
            parser.error("Lighting replay is restricted to training")
        args.lighting_pool = domains.difficult_lighting(json.loads(args.lighting_replay.read_bytes())["rollouts"])
    if args.learn_domain and (args.domain != "train" or args.control != "chunk"):
        parser.error("Exploration requires training domains and chunk control")
    if args.selector == "paired" and (args.objects != 2 or args.trials % 2 or args.task != "pickup"):
        parser.error("Paired evaluation needs two objects and an even pickup trial count")
    if (args.explore or args.residual) and (args.control != "goal" or args.task != "pickup"):
        parser.error("Residual policy requires goal-controlled pickups")
    args.policy = json.loads(args.residual.read_bytes()) if args.residual else None
    if args.budget is None:
        args.budget = 140 if args.task == "placement" else 55
    if min(args.trials, args.budget, args.resolution) <= 0 or args.seed < 0:
        parser.error("Trials, budget and resolution must be positive, and the seed nonnegative")
    if args.selector != "color" and args.objects < 2:
        parser.error("Spatial instructions require multiple objects")
    used = set()
    for root in args.data:
        for path in root.rglob("sim-*/metadata.json"):
            meta = json.loads(path.read_bytes())
            used.update((meta["seed"], meta.get("layout_seed", meta["seed"])))
    if args.policy:
        used.update(args.policy["seeds"])
    if used.intersection(range(args.seed, args.seed + args.trials)):
        parser.error("Rollout scene seeds overlap with the demonstration dataset")
    args.used_seeds = used
    app = launch(args.resolution, render=True)
    try:
        run(app, args)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()


if __name__ == "__main__":
    main()
