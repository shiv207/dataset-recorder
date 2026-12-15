"""Launch the installed Isaac Sim without loading asset browsers or policy examples."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".axiom-cache"


def launch(resolution=256, render=False):
    from isaacsim import SimulationApp

    isaac = Path(os.environ["ISAAC_PATH"])
    portable = Path(os.environ.get("AXIOM_KIT_CACHE", CACHE / "kit")).resolve()
    portable.mkdir(parents=True, exist_ok=True)
    for name, folder in (("OPTIX_CACHE_PATH", "optix"), ("WARP_CACHE_PATH", "warp")):
        path = portable / folder
        path.mkdir(exist_ok=True)
        os.environ.setdefault(name, str(path))
    extra = ["--portable-root", portable.as_posix(), "--/app/extensions/registryEnabled=false"]
    for folder in ("exts", "extscache", "extsDeprecated", "apps"):
        extra += ["--ext-folder", (isaac / folder).as_posix()]
    if render:
        extra += ["--enable", "isaacsim.sensors.experimental.rtx", "--enable",
                  "isaacsim.core.rendering_manager", "--enable", "omni.kit.renderer.core"]
    return SimulationApp(
        {"headless": True, "width": resolution, "height": resolution,
         "window_width": resolution, "window_height": resolution,
         "anti_aliasing": 0, "multi_gpu": False, "fast_shutdown": True,
         "disable_viewport_updates": render, "limit_cpu_threads": int(os.environ.get("AXIOM_SIM_THREADS", "16")),
         "extra_args": extra},
        experience=str(Path(__file__).with_name("headless.kit")),
    )
