"""Report this Windows host and execute a real CUDA BF16 and FFT probe."""

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import tomllib


GPU_QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


class GpuMemorySampler:
    """Sample total adapter memory without importing PyTorch into the simulator."""

    def __enter__(self):
        self.peak = None
        self.process = None
        if shutil.which(GPU_QUERY[0]):
            self.process = subprocess.Popen([*GPU_QUERY, "--loop-ms=250"], stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, text=True,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
        return self

    def _read(self):
        for line in self.process.stdout:
            if line.strip().isdecimal():
                self.peak = max(self.peak or 0, int(line))

    def __exit__(self, *_):
        if self.process is not None:
            self.process.terminate()
            self.process.wait(timeout=5)
            self.reader.join(timeout=2)
            self.process.stdout.close()


def check():
    root = Path(os.environ.get("AXIOM_ISAAC_ROOT", Path.home() / "isaacsim"))
    result = {"python": sys.version, "executable": sys.executable, "os": platform.platform(),
              "disk_free_bytes": shutil.disk_usage(Path.cwd()).free}
    if platform.system() == "Windows":
        info = (ctypes.c_ulonglong * 8)()
        info[0] = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            result.update(ram_bytes=info[1], available_ram_bytes=info[2])
    result["isaac_sim"] = (root / "VERSION").read_text().strip() if (root / "VERSION").is_file() else None
    for name in ("isaacsim.asset.importer.urdf", "isaacsim.robot.surface_gripper",
                 "isaacsim.core.simulation_manager", "isaacsim.sensors.experimental.rtx"):
        config = root / "exts" / name / "config" / "extension.toml"
        if config.is_file():
            with config.open("rb") as stream:
                result.setdefault("isaac_extensions", {})[name] = tomllib.load(stream)["package"]["version"]
    result["isaac_lab_importable"] = importlib.util.find_spec("isaaclab") is not None
    if shutil.which("nvidia-smi"):
        cmd = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,compute_cap,driver_version",
               "--format=csv"]
        result["nvidia_smi"] = subprocess.check_output(cmd, text=True).splitlines()
    if importlib.util.find_spec("torch") is None:
        return result
    import torch

    result.update(torch=torch.__version__, cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16 if bf16 else torch.float32,
                        requires_grad=True)
        spectrum = torch.fft.rfft2((x @ x).float())
        spectrum.abs().mean().backward()
        torch.cuda.synchronize()
        result.update(native_bf16=bf16, compute_capability=torch.cuda.get_device_capability(),
                      cuda_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                      cuda_fft_finite=spectrum.isfinite().all().item(),
                      cuda_backward_finite=x.grad.isfinite().all().item())
    return result


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
