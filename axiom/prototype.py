"""Resume independent Isaac Sim shards with disjoint seeds on one local GPU."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .generate import DEFAULT_DATASET
from .isaac import CACHE, ROOT


def successful_count(root):
    return sum(json.loads(path.read_bytes())["success"] is True for path in root.glob("sim-*/metadata.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=CACHE / "datasets" / "prototype-shards")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.workers, args.episodes) <= 0:
        parser.error("Episode count, worker count and thread count must be positive")
    isaac = Path(os.environ.get("AXIOM_ISAAC_ROOT", Path.home() / "isaacsim")).resolve()
    python = isaac / "kit" / "python" / "python.exe"
    if not python.is_file():
        parser.error(f"Isaac Sim Python was not found at {python}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "generation-plan.json"
    base_count = successful_count(args.existing)
    requested = max(0, args.episodes - base_count)
    if requested > 4000 * args.workers:
        parser.error("The requested per-shard quota exceeds the reserved seed spacing")
    plan = {"workers": args.workers, "existing": str(args.existing.resolve()), "existing_successes": base_count}
    if plan_path.exists():
        if json.loads(plan_path.read_bytes()) != plan:
            parser.error("Resume requires the same original dataset and number of workers")
    else:
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    workers = []
    quotas = []
    for index in range(args.workers):
        shard = args.output / f"shard-{index:02d}"
        target = requested // args.workers + (index < requested % args.workers)
        quotas.append((shard, target))
    try:
        for index, (shard, target) in enumerate(quotas):
            if successful_count(shard) >= target:
                continue
            env = os.environ.copy()
            portable = CACHE / f"kit-prototype-cached-{args.workers}-{index:02d}"
            if not portable.exists():
                portable.mkdir(parents=True)
                for name in ("optix", "cache/nv_shadercache", "cache/shadercache", "cache/DerivedDataCache"):
                    known = CACHE / "kit" / name
                    if known.is_dir():
                        shutil.copytree(known, portable / name)
            env.update(PYTHONPATH=str(isaac / "site"), ISAAC_PATH=str(isaac), CARB_APP_PATH=str(isaac / "kit"),
                       EXP_PATH=str(isaac / "apps"), AXIOM_SIM_THREADS=str(args.threads),
                       AXIOM_KIT_CACHE=portable.as_posix(), OPTIX_CACHE_PATH=str(portable / "optix"),
                       WARP_CACHE_PATH=str(portable / "warp"))
            system = Path(env.get("SystemRoot", r"C:\Windows"))
            env["PATH"] = os.pathsep.join(map(str, (system / "System32", system, system / "System32" / "Wbem")))
            log = args.output / f"shard-{index:02d}.log"
            with log.open("ab") as stream:
                worker = subprocess.Popen([str(python), "-u", "-m", "axiom.generate", "--episodes", str(target),
                                           "--max-attempts", str(2 * target), "--output", str(shard), "--resume",
                                           "--negative-trials", str(target // 20),
                                           "--random-home", "--seed", str(1_000_000 + 10_000 * index)], cwd=ROOT, env=env,
                                          stdout=stream, stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            workers.append((worker, log))
            print(f"Started {shard.name} with target {target}. Log {log}", flush=True)
            time.sleep(2)
        while any(worker.poll() is None for worker, _ in workers):
            completed = base_count + sum(successful_count(shard) for shard, _ in quotas)
            print(f"AXIOM prototype successes {completed}/{args.episodes}", flush=True)
            if any(worker.poll() not in (0, None) for worker, _ in workers):
                break
            time.sleep(20)
        failed = [str(log) for worker, log in workers if worker.poll() not in (0, None)]
        if failed:
            raise RuntimeError("Isaac worker failed. Check " + ", ".join(failed))
        completed = base_count + sum(successful_count(shard) for shard, _ in quotas)
        if completed < args.episodes:
            raise RuntimeError(f"Prototype did not reach the requested total: {completed}/{args.episodes}")
        print(f"AXIOM prototype successes {completed}/{args.episodes}", flush=True)
    finally:
        for worker, _ in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=10)


if __name__ == "__main__":
    main()
