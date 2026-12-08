# JESTER handoff

The first training task is **pick up the yellow block and place it on top of the red block**. The operator moves one Dobot Magician, and JESTER mirrors the measured Cartesian pose on the other. The follower uses a vacuum suction cup. A Hikrobot MV-CE050-30UC records the workspace through its USB3 Vision interface.

## Where collection stopped

| Directory | Takes | Success | Failure | Unlabeled | Image and sample pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dataset/yellow-on-red/` | 55 | 29 | 15 | 11 | 18,951 |
| `dataset-backup-20261208-134143-856079/yellow-on-red/` | 3 | 0 | 0 | 3 | 467 |

The counts describe the initial public snapshot. The backup contains the takes from before the reset. `dataset-demo/` contains format metadata and zero takes. Start curation with the current directory. Keep the backup separate unless you deliberately review and include it.

Every JSONL image reference in the snapshot matched a saved JPEG, and each episode's row count matched its metadata. The image size was 480 × 480, with 1.00x digital zoom and a 10 Hz target. A target rate can differ from the saved cadence. Training has yet to start.

## Resume collection

Use Python 3.12, `uv`, and Node.js. Run the setup and launcher from this directory.

```bash
uv sync --python 3.12 --extra recorder
npm ci
npm start
```

Select the correct **Leader** and **Follower** ports. Keep **Record Hikrobot images** checked. The standard two-arm launcher moves both arms to X 200 mm, Y 0 mm, Z 50 mm, rotation 0° before tracking. Clear both workspaces before opening the recorder. Handheld leader mode skips startup motion.

Press **F8** to record and **F9** to toggle suction. Turn suction off above the red block. Label success once the yellow block stays on top after release. Press **F8** to save. Normal shutdown also saves an active take with samples. JESTER restores the last saved instruction and zoom and starts at the next episode number. A force quit or power loss can leave a hidden partial take. See [the recording guide](README.md#record-demonstrations) for controls and recovery.

The vendor SDK lives outside this repo. On the original Mac it is under `~/.local/share/jester/mvs/`. For a new Mac, install the [Hikrobot MVS macOS SDK](https://www.hikrobotics.com/en/machinevision/service/download/) and set `JESTER_MVS_PYTHON` to its `MvImport` folder. The Hikrobot is a USB3 Vision camera. Use `--hikrobot` for this camera. The laptop webcam is a different capture path.

## Code map

| File | Responsibility |
| --- | --- |
| `desktop/main.cjs`, `desktop/renderer.js` | Electron port selection and launch. |
| `main.py`, `robot.py` | Startup, workspace and alarm checks, and leader-to-follower tracking. The follower takes the latest valid XYZR and keeps one move outstanding. |
| `pydobot-modified2/` | Local Dobot serial SDK and protocol commands. |
| `recorder/jester.py`, `recorder/ui.py` | Robot worker, suction control, recorder window, and live role swap. A swap saves the active take and pauses tracking until the operator resumes. |
| `recorder/hikrobot_camera.py`, `recorder/sources.py` | MVS frame capture, preview, and digital zoom. |
| `recorder/episodes.py` | Pairing robot and camera samples, writing JPEG and JSONL, and publishing episode directories. |

Run `uv run --extra recorder python -m unittest discover` for the test suite. The tests use stand-ins for robot hardware. Physical checks on the original Mac confirmed both Dobots could return to home, and that live Hikrobot frames could be saved with live Dobot poses.

## Before training

Split by whole episode so adjacent frames stay in the same split. Inspect the unlabeled takes and keep failure examples explicit. In `data.jsonl`, `state.end_effector_pose` is the measured follower pose, while `action.target_pose` is the last motion target acknowledged by the controller. A target can repeat or be null. `action.suction_on` is the commanded vacuum state. The recorder has no vacuum pressure feedback.

Use each row's actual timestamps to check spacing and each episode's `skipped_ticks` to find gaps. Read [the LeRobot conversion notes](README.md#convert-a-dataset-to-lerobot-v3) for field mappings. Keep the original episode folders for re-export.
