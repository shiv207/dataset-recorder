"""Isaac-only supervised reset views. These are not trajectory demonstrations."""
import argparse
import traceback

from .isaac import CACHE, launch
from .mesh_run import ASSET
from .generate import sample_home, instruction_for
from . import domains


def collect(app, count):
    import numpy as np
    from .simulation import Tabletop, SceneSpec, NoFreeLayout
    from .workspace import goal_training_label
    from .calibration import rectify
    folder = CACHE / "transfer-v3" / "resets"
    folder.mkdir(parents=True, exist_ok=True)
    sim = Tabletop(app, ASSET, 256, camera_markers=True, object_count=3)
    for seed in range(4500000, 4500000 + count):
        path = folder / f"{seed}.npz"
        if path.exists():
            continue
        try:
            spec = SceneSpec.sample(seed, 3)
        except NoFreeLayout:
            continue
        spec, env = domains.sample(spec, seed, "train")
        if seed % 5 == 0:
            env["exposure"] = .68 + (seed % 11)*.015
        sim.environment = env
        sim.reset(spec, home=sample_home(seed))
        pose, joints = sim.observation()
        try:
            rgb = rectify(domains.camera_effects(sim.rgb(), env, seed))
        except ValueError as exc:
            print("Calibration skipped", seed, exc, flush=True)
            continue
        blocks = (spec, *spec.distractors)
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, rgb=rgb, pose=pose, joints=joints,
                            labels=[goal_training_label(vars(b)) for b in blocks],
                            instructions=[instruction_for(seed, b.color) for b in blocks])
        tmp.replace(path)
        if seed % 10 == 0:
            print("Saved", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ros-env", action="store_true")
    parser.add_argument("--count", type=int, default=400)
    args = parser.parse_args()
    app = launch(256, render=True)
    try:
        collect(app, args.count)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
