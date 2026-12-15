"""Sequential local mesh training and paired simulation trials. Run with training Python."""
import json
import subprocess
import sys
from .isaac import CACHE, ROOT

DATA = CACHE / "datasets/mesh-v1"
ASSET = CACHE / "assets/mesh-v1/dobot_magician/dobot_magician.usda"
OUT = CACHE / "checkpoints/mesh-v1"
RUN = CACHE / "mesh-run"


def run(name, module, *args, sim=False):
    command = [ROOT / "scripts/isaac.cmd"] if sim else [sys.executable, "-u", "-m"]
    print(name, flush=True)
    with (RUN / f"{name}.log").open("ab") as log:
        subprocess.run([*command, "axiom." + module, *map(str, args)], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def trial(name, seed, count, *options):
    report = RUN / f"{name}.json"
    if not report.exists():
        run(name, "evaluate", "--asset", ASSET, "--checkpoint", OUT / "best.pt",
            "--policy-device", "cuda", "--data", DATA, "--control", "goal", "--random-home",
            "--camera-mount", "fiducial", "--seed", seed, "--trials", count, "--report", report,
            *options, sim=True)
    result = json.loads(report.read_bytes())
    print(name, result["successes"], "/", result["trials"], flush=True)
    return report


def main():
    RUN.mkdir(exist_ok=True)
    run("pilot-validation", "data", DATA)
    if sum(json.loads(p.read_bytes())["success"] for p in DATA.glob("sim-*/metadata.json")) < 100:
        run("collect", "generate", "--asset", ASSET, "--random-home", "--episodes", 100,
            "--negative-trials", 10, "--max-attempts", 175, "--seed", 610000, "--output", DATA,
            "--resume", sim=True)
    run("validation", "data", DATA)
    resume = ["--resume"] if (OUT / "latest.pt").exists() else []
    run("train", "train", "--data", DATA, "--output", OUT, "--epochs", 14, *resume)
    trial("supervised", 710000, 100)
    exploration = trial("explore", 720000, 100, "--explore")
    residual = RUN / "residual.json"
    run("policy-gradient", "residual", exploration, residual)
    trial("refined", 710000, 100, "--residual", residual)
    clearance_trials()


def clearance_trials():
    residual = RUN / "residual.json"
    trial("lower", 730000, 100, "--clearance-mm", 3)
    trial("lower-rl", 730000, 100, "--clearance-mm", 3, "--residual", residual)
    trial("clearance-control", 730000, 100)


if __name__ == "__main__":
    main()
