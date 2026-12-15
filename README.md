# JESTER

Dual Dobot Magician teleoperation system.

JESTER establishes a real-time master-slave relationship between two Dobot Magician robotic arms. By capturing the end-effector position vector from the leader arm ("Monkey Do"), JESTER replicates every movement onto the follower arm ("Monkey Follow") with minimal latency and high positional fidelity.

![Teleop Workflow](git_assets/overview_1.png)

The AXIOM experiments use this recorder's episode format for local Dobot simulation and learning. See [AXIOM commands and calibration](docs/axiom.md) and [measured progress](PROGRESS.md).

---

## Record demonstrations

Recording runs inside JESTER. If you enable camera capture, point the camera at the follower arm and its workspace. Each episode contains follower telemetry and the commands JESTER sent to that arm.

### Select the robot ports in Electron

From the project folder, install the Python recorder and the desktop launcher. You need Node.js and npm for the launcher.

```bash
uv sync --python 3.12 --extra recorder
npm ci
npm start
```

Choose the **Follower** and **Leader** from the USB port lists. Leave **Leader** empty for one Dobot. Click **Swap roles** to reverse an assigned pair or **Refresh devices** after plugging in a USB cable. Click **Open recorder**. Leave **Record Hikrobot images** checked to save images with each take, or clear it for robot data only. The recording controls open in their own window. While the recorder is open, click **Swap roles** to switch the connected arms. The recorder saves an active take, lets the previous move finish, and pauses tracking. Check the new roles, then click **Resume tracking**. Open a new take to record the new follower. Close the recorder to select different USB ports. When you open a two-arm session, both arms move to the home pose (X 200 mm, Y 0 mm, Z 50 mm, rotation 0°) before tracking starts. Keep their workspaces clear. Handheld leader mode skips both startup moves.

### Set up and collect an episode

Install the recorder with Python 3.12 and `uv`.

```bash
uv sync --python 3.12 --extra recorder
```

Connect the Dobot Magician over USB and attach the suction cup. Start the recorder with the arm and tool clear.

```bash
uv run --extra recorder python main.py --record
```

With one detected Dobot, the recorder opens its serial port automatically. If discovery fails or finds several candidates, run `uv run python main.py --list-ports` and pass the correct port with `--follower /dev/cu.usbserial-1410`. On Windows, pass the arm's `COM` port name. For the Hikrobot USB3 Vision camera, add `--hikrobot`. For a standard webcam, add `--with-camera`. On macOS, camera capture requires FFmpeg and uses the only available external camera or accepts an explicit `--camera-name`. On other platforms, select the webcam by index with `--camera`. On macOS, grant camera access to your terminal or Python when prompted.

Single-arm mode sends no arm motion at startup. Move the Dobot through your existing controller. The recorder reads the pose and controls suction over USB, so the motion controller must support that connection arrangement. If the motion controller needs the same USB port exclusively, integrate the recorder with its SDK using the adapter below. External motion targets are saved as null unless that adapter supplies them.

For a two-arm JESTER session, provide the leader port as well. Use `--external-leader` when the leader is moved by its handheld controller.

```bash
uv run --extra recorder python main.py --record \
  --leader /dev/cu.usbserial-1410 --follower /dev/cu.usbserial-1420
```

1. Check that the follower pose updates when you move the leader. Recorder mode sends suction OFF at startup to establish its initial state. Clear the cup before starting or closing the app.
2. Choose a language instruction from the menu or type your own. Press **F8** or **Record** once the follower is ready.
3. Demonstrate the movement with the existing teleop controls. Press **F9** or click **Suction** to toggle the cup. Turn suction off to release the block. The button updates after the Dobot acknowledges the command.
4. Select **Success** or **Failure** when you know the outcome. Press **F8** or **Stop and save** to finish. To throw away the current take, click **Discard take** before saving. Closing the window saves an active take that has frames.

Success rate counts labeled, saved episodes. Unlabeled episodes have `"success": null`. Reopen the same output directory to continue numbering. A test take can tell you whether to lower `--fps` if the skipped count climbs during motion. Use `--image-size 224` for smaller JPEGs. The default is 480 pixels square.

If the camera disconnects, the recorder reopens it every second and marks missed ticks in the episode metadata. If a robot read fails, JESTER continues polling and the recorder skips ticks without valid telemetry. If reconnecting the cable invalidates the serial port, restart JESTER. The terminal logs saves, device status changes, and file errors.

### Continue recording after a restart

Stop and save a take, close the recorder window, or press Ctrl-C in its terminal. A normal shutdown saves an active take if it contains samples. Reopen the same dataset to continue with the next episode number. JESTER restores the last saved instruction and camera zoom. A forced quit or power loss can leave a partial take, which stays separate from the saved episodes.

### Hikrobot USB3 Vision camera

The Hikrobot MV-CE050-30UC uses the native MVS SDK. On this Mac, the runtime and Python bindings are under `~/.local/share/jester/mvs/`. On another Mac, install the [Hikrobot MVS macOS SDK](https://www.hikrobotics.com/en/machinevision/service/download/) and set `JESTER_MVS_PYTHON` to the vendor sample's `MvImport` folder. Close MVS or any other app using the camera before opening JESTER. If several cameras share the model name, pass the camera serial with `--camera-name`.

Type a **Zoom** value from 1.00x to 4.00x and press Enter before recording. JESTER uses a centered digital crop in both the preview and saved images. Zoom stays fixed during a take and is stored as `camera_zoom` in the episode metadata. Use `--camera-zoom` to set the initial value. If you supply camera intrinsics, they apply at that initial zoom. Episodes taken at a different zoom leave the intrinsics empty.

The recorder waits for a fresh image and robot pose before it enables **Record**. Each saved row references its JPEG and records both read times, so you can check their alignment later.

### Read a saved episode

The default instruction is **Pick up the yellow block and place it on top of the red block**. These takes are saved under `dataset/yellow-on-red/`. Mark **Success** once the yellow block stays on the red block after release.

```text
dataset/
  dataset_info.json
  episode_0001/
    metadata.json
    data.jsonl
    frames/
      00000.jpg
      00001.jpg
  episode_0002/
    ...
```

With camera capture enabled, each line in `data.jsonl` points to one JPEG. Without a camera, `image` and `camera_t_s` are null and the episode has no `frames/` folder. For example, a shortened row omitting the timestamp and action bookkeeping fields has this shape.

```json
{
  "frame_index": 7,
  "t_s": 0.800,
  "camera_t_s": 0.781,
  "robot_t_s": 0.793,
  "image": "frames/00007.jpg",
  "instruction": "Pick up the yellow block and place it on top of the red block",
  "state": {
    "end_effector_pose": [211.5, 6.0, 44.3, 0.0],
    "joint_angles": [1.6, 33.1, 42.8, 0.0],
    "suction_on": true,
    "suction_on_duration_s": 0.280
  },
  "action": {
    "target_pose": [220.0, 6.0, 45.0, 0.0],
    "suction_on": true
  }
}
```

`metadata.json` holds the instruction, outcome, source, tool, UTC start and end times, image size, target rate, and skipped tick counts by reason. Pass `--camera-intrinsics calibration.json` to store a calibration JSON object in saved-image coordinates. Frames preserve aspect ratio and have black padding where needed. If calibration comes from the raw camera, scale the focal lengths and scale and offset the principal point for the resized and padded image.

The recording clock schedules samples using host monotonic time. `timestamp_unix_ns` anchors each row to the wall clock at episode start. `camera_t_s` and `robot_t_s` are host timestamps taken when the reads return. They approximate sensor acquisition times, with at most one sampling interval between the recorded read timestamps. A row requires a new follower pose and, when camera capture is enabled, a new image. Use `t_s` differences and `skipped_ticks` to inspect the cadence.

Pose and motion target use `[x_mm, y_mm, z_mm, r_deg]`. A motion target is the last acknowledged absolute Cartesian command, which can carry forward across rows. Use `motion_sequence` to detect changes and `motion_t_s` for the acknowledgement time. The target and those fields are null before the first acknowledged move. A negative command timestamp means the command preceded the episode. Suction fields describe the acknowledged output command. JESTER has no vacuum pressure sensor to confirm a grasp.

The recorder publishes a numbered directory after it writes the frames, rows, and metadata. If the process stops during a take or encounters a write error, look for a hidden `.partial-episode-*` folder. To salvage data from it, check the JSONL and keep the contiguous prefix whose rows parse and whose JPEGs decode. Identify and label salvaged data separately before training.

### Connect another teleop interface

`recorder/jester.py` is the adapter for the bundled JESTER loop. It reads follower pose using `RobotController.read_pose()`, takes the target from `RobotController.last_motion` after the SDK acknowledges `move_to()`, and sends suction through `set_suck_immediate()`. The latter sends an unqueued command so the pump can switch while a move is queued. [Dobot Magician serial protocol](https://download.dobot.cc/development-protocol/dobot-magician/pdf/en/Dobot-Communication-Protocol-V1.1.5.pdf#page=25)

For another SDK or simulator, keep the original teleop loop in charge of the connection. Publish an immutable `RobotSample` from the teleop owner after each valid pose read, with `time.monotonic()` as its timestamp. Use `None` for unavailable joint angles or motion commands, and clear the latest sample after a failed pose read. Fill `MotionCommand` from the exact target acknowledged by the SDK. Route suction requests to that same owner and timestamp the acknowledgement. The `Recorder` constructor takes two callbacks that return the latest `Frame` and `RobotSample`; keep both callbacks as snapshot reads with no I/O.

### Convert a dataset to LeRobot v3

Use the LeRobot Python API in a separate training environment. For a vision dataset, choose saved episodes that contain images and share the same image size, action definition, and target rate. Verify that each row's JPEG decodes, and inspect successive `t_s` differences for gaps. For fixed-rate training, split on gaps or select contiguous, near-uniform takes. Choose how to mask rows without an acknowledged target before exporting action labels.

Call `LeRobotDataset.create(..., fps=target_fps, use_videos=False)`. Define `observation.images.overhead` as an `image` with shape `(3, H, W)`, `observation.state` as float32 with shape `(6,)`, and `action` as float32 with shape `(5,)`. For each selected row, pass these fields to `add_frame()`.

| LeRobot field | Recorded value |
| --- | --- |
| `observation.images.overhead` | JPEG decoded as RGB, for example with `PIL.Image.open(path).convert("RGB")` |
| `observation.state` | Measured XYZR, suction as 0 or 1, and suction duration in seconds |
| `action` | Commanded XYZR and commanded suction as 0 or 1 |
| `task` | The language instruction |

If all episodes have joints, you can include four joint values in the state vector and declare a shape of `(10,)`. Call `save_episode()` after each take or contiguous segment and `finalize()` after the last save. Preserve `t_s` and the episode labels in an auxiliary feature or sidecar if you need the original timing and outcomes. Use fresh contiguous indices for LeRobot's fixed-rate timestamps. [LeRobot v3 recording guide](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) · [LeRobot dataset API](https://huggingface.co/docs/lerobot/en/api/datasets)

## Architecture

The system operates through an integrated four-stage pipeline designed for low latency and smooth trajectory execution.

1. **Leader Arm (Master / "Monkey Do")**  
   Physical motion applied to the master arm serves as the spatial input for the teleoperation system.

2. **Position Vector Extraction (Read XYZ)**  
   Cartesian position vectors $(X, Y, Z, R)$ and joint angles $(J_1, J_2, J_3, J_4)$ are continuously requested from the leader arm's end effector via high-speed serial communication.

3. **Follower Replication (Slave / "Monkey Follow")**  
   The follower tracks the latest leader pose within the working range. JESTER keeps one follower move outstanding so old poses do not build up in the command queue.

4. **End Effector Control**  
   Auxiliary tools, including the follower arm's pneumatic suction cup, are managed independently through keyboard hotkeys or the telemetry interface.

---

## Technical Specifications

### Position Vector Pipeline

#### 1. Leader Telemetry Extraction
The system polls the leader arm over a 115,200 baud USB serial interface using the `GET_POSE` command protocol. The 32-byte payload is unpacked into 32-bit floating-point Cartesian coordinates:

$$
\mathbf{P}_{\text{raw}} = \begin{bmatrix} X \\ Y \\ Z \\ R \end{bmatrix}
$$

JESTER sends the latest valid measured XYZR values directly to the follower. Follower movement still takes time to complete.

#### 2. Follower Movement Replication
- **Synchronized Homing**: Upon initialization, both master and slave arms home to a shared neutral pose $(X: 200\text{ mm}, Y: 0\text{ mm}, Z: 50\text{ mm}, R: 0^\circ)$.
- **Relative Delta Mapping**: Spatial displacements on the master arm relative to neutral dictate target positions for the slave arm:

$$
\begin{aligned}
X_{\text{target}} &= \text{NEUTRAL}_X + (X_{\text{leader}} - \text{NEUTRAL}_X) \\
Y_{\text{target}} &= \text{NEUTRAL}_Y + (Y_{\text{leader}} - \text{NEUTRAL}_Y) \\
Z_{\text{target}} &= \text{NEUTRAL}_Z + (Z_{\text{leader}} - \text{NEUTRAL}_Z)
\end{aligned}
$$

- **Workspace Envelope Constraints**: Tracking holds at the last accepted target when the leader leaves JESTER's working range. Tracking resumes when the leader comes back into range. JESTER checks joint limits and the combined reach as well as these coordinate limits:
  - $X \in [120.0\text{ mm}, 300.0\text{ mm}]$
  - $Y \in [-250.0\text{ mm}, 250.0\text{ mm}]$
  - $Z \in [-40.0\text{ mm}, 140.0\text{ mm}]$
- **Repeated poses**: The follower skips identical targets. Small changes in position or rotation still produce a new target once the previous move finishes.
- **Asynchronous Execution**: The follower uses joint-interpolated PTP instructions (`MOVJ_XYZ`) with Cartesian targets. If a trajectory-limit alarm occurs, JESTER waits for a different reachable target before attempting recovery. Other follower alarms stay visible for diagnosis.

---

## Interface & Telemetry

The desktop interface, rendered with Dear PyGui, provides real-time telemetry and diagnostic metrics:

- **2D Spatial Scope**: Live XY plane visualization showing master, slave, and neutral spatial vectors.
- **Telemetry Console**: Real-time position tracking, Z-depth status indicators, active port connections, and Euclidean position error:

$$
\Delta = \sqrt{(X_{\text{leader}} - X_{\text{follower}})^2 + (Y_{\text{leader}} - Y_{\text{follower}})^2 + (Z_{\text{leader}} - Z_{\text{follower}})^2}
$$

- **End Effector Diagnostics**: Direct status monitor and toggle for end-effector suction attachments.

---

## Getting Started

### Requirements
- Python 3.12 or later
- `uv` package manager
- Two Dobot Magician robotic arms connected via USB serial

### Quick Start

1. Install dependencies:
   ```bash
   uv sync
   ```

2. Discover connected serial devices:
   ```bash
   uv run python main.py --list-ports
   ```

3. Launch teleoperation:
   ```bash
   uv run python main.py
   ```

### Command Line Options

```bash
# Explicitly assign leader and follower serial ports
uv run python main.py --leader /dev/cu.usbserial-1410 --follower /dev/cu.usbserial-1420

# Swap master and slave assignments
uv run python main.py --swap

# Skip the startup moves to neutral
uv run python main.py --no-home

# Use the leader's handheld controller while JESTER reads the leader over USB
uv run python main.py --external-leader --leader /dev/cu.usbserial-1410 --follower /dev/cu.usbserial-1420
```

---

## Keybindings

| Key | Function |
| :--- | :--- |
| **S** | Toggle follower suction cup |
| **Q** | Safely exit application and release serial connections |

> **Safety Notice**: Ensure both workspace envelopes are clear before launching. Both robotic arms execute homing maneuvers to `X: 200mm, Y: 0mm, Z: 50mm` on initialization.
