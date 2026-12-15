# AXIOM environment

Inspected on December 11, 2026. AXIOM runs on the Windows host that contains the JESTER recorder and Isaac Sim. Its runtime and generated files are isolated in `.axiom-cache/`.

| Component | Observed |
| --- | --- |
| Host | Windows 11 build 26200, 31.43 GiB usable RAM |
| Workspace volume | About 277.2 GiB free on `C:`, backed by a 1 TB NVMe SSD |
| Adapter | GeForce RTX 5060 Laptop GPU, driver 616.56, WDDM, compute capability 12.0 |
| Dedicated GPU memory | 8,151 MiB reported by `nvidia-smi`. Initial idle use was 1,368 MiB |
| System Python | CPython 3.14.5, PyTorch `2.12.0+cpu`. CUDA unavailable in this interpreter |
| Training Python | Isolated CPython 3.14.5 with PyTorch `2.11.0+cu130`. Device allocation, BF16 matrix multiplication, FP32 real FFT, and backward all executed successfully |
| Isaac Sim | `6.1.0-rc.26+release.49347.2d230af4.gl` at `%USERPROFILE%\isaacsim`, with Python 3.12.13 |
| Local extensions | URDF importer 3.11.10, surface gripper 3.6.3, simulation manager 1.17.1, experimental RTX sensors 1.9.0 |
| Isaac Lab | No installation found in the checked local runtimes. Isaac Lab lists `v3.0.0-EA` as compatible with Isaac Sim 6.1. Direct Isaac Sim is sufficient for the one-tabletop generator. [Isaac Lab compatibility](https://github.com/isaac-sim/IsaacLab/blob/main/README.md#isaac-sim-compatibility) |

The launcher uses the installed binary distribution. It supplies the shipped Python executable explicitly and keeps the inherited DLL search path short. The first default launch stalled in an example that resolves remote assets. The project experience uses local URDF primitives and a portable cache. Its PhysX-only checks skip the RTX render pipeline. The rendered workload uses one RTX camera and CPU PhysX at 120 Hz. PyTorch training and CUDA inference profiling use the isolated environment after Isaac exits. [Isaac Sim system requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)

## Existing JESTER system

- `desktop/` runs the Electron controls. `main.py` owns the Dear PyGui UI and JESTER tracking. `robot.py` exposes `RobotPose` and `RobotController`, with the bundled `pydobot-modified2` SDK. The tracking path sends acknowledged absolute Cartesian PTP commands in millimetres and degrees and keeps at most one move outstanding.
- `recorder/jester.py` owns the robot worker and publishes cached `RobotSample` values. `recorder/sources.py` and `recorder/hikrobot_camera.py` supply frames. `recorder/episodes.py` syncs samples and writes numbered JSONL/JPEG episode directories. Suction sends two protocol bytes, actuator enable `1` and the requested vacuum boolean, through `set_suck_immediate`. There is no physical pressure or attachment telemetry. [Dobot communication protocol](https://download.dobot.cc/development-protocol/dobot-magician/pdf/en/Dobot-Communication-Protocol-V1.1.5.pdf#page=25)
- The current `dataset/yellow-on-red/` contains 55 episodes and 18,951 decoded JPEGs. Labels are 29 successes, 15 failures and 11 unlabeled. The separate backup has three earlier unlabeled episodes and 467 rows. `dataset-demo/` contains schema metadata. The repository had a clean `main` worktree before AXIOM edits.
- The real data includes 480 × 480 crops at 1× digital zoom from a Hikrobot MV-CE050-30UC. The target rate was 10 Hz. The validator found 4,769 gaps exceeding 150 ms in the primary snapshot. Saved camera intrinsics are null in the inspected episode. The physical workspace, crop extrinsics and cup-lip Z offset still need a measured calibration.
- A passive Windows serial inventory reported two generic Bluetooth ports and no USB Dobot serial endpoint. The recorder's configured Hikrobot SDK path was absent from the host environment.
- The physical frames contain the recorder's letterbox padding. A coarse fit from eight visible wrist positions in episode 55 showed image columns decreasing with robot X and rows increasing with robot Y, opposite the nominal simulator axes. This identifies an orientation mismatch for calibration. The manually annotated fit is a diagnostic, with independent calibration targets still needed for live motion.
- The recorded state supplies measured XYZR and up to four joint values. The action supplies the most recent accepted absolute XYZR target and suction command. AXIOM uses the next acknowledged command when its acknowledgement falls after the current observation and within the next contiguous sample. Otherwise it retains the current command. The reader computes the target minus measured pose in metres and wrapped radians, masks missing joints and unavailable attachment labels, and truncates windows at timing gaps. The existing recordings remain read-only inputs.

## Reproduction

```powershell
python -m axiom.environment
uv --cache-dir .axiom-cache/uv venv .axiom-cache/train --python 3.14
uv --cache-dir .axiom-cache/uv pip install --python .axiom-cache/train/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cu130 torch==2.11.0+cu130 numpy pillow
.\.axiom-cache\train\Scripts\python.exe -m axiom.environment
```

The last command allocates BF16 tensors, runs CUDA matrix multiplication and FP32 real FFT, and checks gradient finiteness. Run it with Isaac Sim closed. The standalone launcher uses `%AXIOM_ISAAC_ROOT%` if set. [PyTorch installation](https://pytorch.org/get-started/locally/)
