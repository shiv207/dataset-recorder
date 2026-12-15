"""Pair fresh observations at a fixed cadence and publish complete episodes."""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Callable

import cv2

from .sources import Frame, RobotSample

LOG = logging.getLogger(__name__)
EPISODE_NAME = re.compile(r"episode_([0-9]{4,})")
DATASET_INFO = {
    "schema_version": 1,
    "episode_format": "jsonl+jpeg",
    "robot_type": "dobot_magician",
    "tool_type": "vacuum_suction_cup",
    "cartesian_order": ["x_mm", "y_mm", "z_mm", "r_deg"],
    "joint_order": ["j1_deg", "j2_deg", "j3_deg", "j4_deg"],
    "action_type": "absolute_cartesian_target",
}


def _write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _utc(unix_ns: int) -> str:
    return datetime.fromtimestamp(unix_ns / 1e9, tz=timezone.utc).isoformat()


class Dataset:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        info_path = directory / "dataset_info.json"
        if info_path.exists():
            if json.loads(info_path.read_text(encoding="utf-8")) != DATASET_INFO:
                raise ValueError(f"Incompatible dataset schema in {info_path}")
        else:
            # Concurrent recorders publish the same schema.
            with tempfile.TemporaryDirectory(prefix=".schema-", dir=directory) as staging:
                temp = Path(staging) / info_path.name
                _write_json(temp, DATASET_INFO)
                temp.replace(info_path)

    def summary(self) -> tuple[int, int, int, int]:
        last_id = saved = successes = labeled = 0
        for path in self.directory.iterdir():
            match = EPISODE_NAME.fullmatch(path.name)
            if match is None or not path.is_dir():
                continue
            last_id = max(last_id, int(match[1]))
            try:
                label = json.loads((path / "metadata.json").read_text(encoding="utf-8"))["success"]
            except (OSError, ValueError, KeyError):
                LOG.warning("Cannot read episode metadata in %s", path)
                continue
            saved += 1
            labeled += label is not None
            successes += label is True
        return last_id + 1, saved, successes, labeled

    def last_saved_metadata(self) -> dict:
        episodes = (
            (int(match[1]), path) for path in self.directory.iterdir()
            if (match := EPISODE_NAME.fullmatch(path.name)) and path.is_dir()
        )
        for _, path in sorted(episodes, reverse=True):
            try:
                metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(metadata, dict) and "success" in metadata:
                return metadata
        return {}

    def publish(self, staging: Path, metadata: dict) -> Path:
        episode_id, *_ = self.summary()
        while True:
            destination = self.directory / f"episode_{episode_id:04d}"
            _write_json(staging / "metadata.json", {**metadata, "episode_number": episode_id})
            try:
                staging.rename(destination)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not destination.exists():
                    raise
                episode_id += 1
            else:
                return destination


class Episode:
    def __init__(self, dataset: Dataset, instruction: str, started_at: float, unix_ns: int) -> None:
        self.dataset = dataset
        self.instruction = instruction
        self.started_at = started_at
        self.unix_ns = unix_ns
        self.success: bool | None = None
        self.path = Path(tempfile.mkdtemp(prefix=".partial-episode-", dir=dataset.directory))
        self._rows = (self.path / "data.jsonl").open("w", encoding="utf-8", buffering=1)
        self.count = 0
        self.used_gripper = False
        self.used_suction = False
        self.skipped: Counter[str] = Counter()
        self.last_frame_at = self.last_pose_at = self.last_step_at = started_at
        self.camera_zoom: float | None = None

    def append(self, now: float, frame: Frame | None, robot: RobotSample) -> None:
        image_path = f"frames/{self.count:05d}.jpg" if frame is not None else None
        motion = robot.motion
        row = {
            "frame_index": self.count,
            "timestamp_unix_ns": self.unix_ns + round((now - self.started_at) * 1e9),
            "t_s": now - self.started_at,
            "image": image_path,
            "camera_t_s": frame.captured_at - self.started_at if frame is not None else None,
            "robot_t_s": robot.captured_at - self.started_at,
            "instruction": self.instruction,
            "state": {
                "end_effector_pose": robot.pose,
                "joint_angles": robot.joints,
                "suction_on": robot.suction_on,
                "gripper_closed": robot.gripper_closed,
                "suction_on_duration_s": (
                    robot.captured_at - robot.suction_on_since
                    if robot.suction_on_since is not None else 0.0
                ),
            },
            "action": {
                "target_pose": motion.target if motion else None,
                "motion_sequence": motion.sequence if motion else None,
                "motion_t_s": motion.acknowledged_at - self.started_at if motion else None,
                "suction_on": robot.suction_on,
                "gripper_closed": robot.gripper_closed,
                "suction_t_s": (
                    robot.suction_changed_at - self.started_at
                    if robot.suction_changed_at is not None else None
                ),
            },
        }
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        if frame is not None:
            encoded, jpeg = cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not encoded:
                raise OSError(f"Cannot encode {image_path}")
            (self.path / "frames").mkdir(exist_ok=True)
            (self.path / image_path).write_bytes(jpeg)
        self._rows.write(line + "\n")
        self.count += 1
        self.used_gripper |= robot.gripper_closed is not None
        self.used_suction |= robot.suction_on is True
        if frame is not None:
            self.last_frame_at = frame.captured_at
            self.camera_zoom = frame.zoom
        self.last_pose_at = robot.captured_at
        self.last_step_at = now

    def finish(self, ended_at: float, settings: dict) -> Path:
        self._rows.flush()
        os.fsync(self._rows.fileno())
        self._rows.close()
        for image in (self.path / "frames").glob("*.jpg"):
            # Windows commits files through a writable descriptor.
            with image.open("r+b") as stream:
                os.fsync(stream.fileno())
        duration = max(ended_at, self.last_step_at) - self.started_at
        tool = settings["tool_type"]
        if self.used_gripper:
            tool = "multiple" if self.used_suction else "gripper"
        return self.dataset.publish(self.path, {
            **settings,
            "tool_type": tool,
            "instruction": self.instruction,
            "success": self.success,
            "started_at": _utc(self.unix_ns),
            "ended_at": _utc(self.unix_ns + round(duration * 1e9)),
            "duration_s": duration,
            "frame_count": self.count if settings["camera_enabled"] else 0,
            "sample_count": self.count,
            "camera_zoom": self.camera_zoom,
            "camera_intrinsics": (settings.get("camera_intrinsics")
                                  if self.camera_zoom == settings.get("camera_calibration_zoom", 1.0) else None),
            "skipped_ticks": dict(self.skipped),
        })

    def discard(self) -> None:
        self.close()
        shutil.rmtree(self.path)

    def close(self) -> None:
        self._rows.close()


@dataclass(frozen=True)
class RecordingStatus:
    next_episode: int
    saved: int
    successes: int
    labeled: int
    active: bool = False
    busy: bool = False
    frames: int = 0
    skipped: int = 0
    success: bool | None = None
    message: str = "Ready"


class Recorder:
    """The worker owns the episode, the sampling deadlines, and the output files."""

    def __init__(
        self, dataset: Dataset, fps: int, frame: Callable[[], Frame | None] | None,
        robot: Callable[[], RobotSample | None], settings: dict,
    ) -> None:
        self.dataset = dataset
        self.period = 1 / fps
        self.frame = frame
        self.robot = robot
        self.settings = {**DATASET_INFO, **settings, "target_fps": fps,
                         "camera_enabled": frame is not None,
                         "max_pair_skew_s": self.period if frame is not None else None}
        self.status = RecordingStatus(*dataset.summary())
        self._commands: Queue[tuple[str, str | bool | Future[None] | None, float, int]] = Queue()
        self._episode: Episode | None = None
        self._next_tick = 0.0
        self._worker = Thread(target=self._run, name="episode-recorder")
        self._worker.start()

    def request(self, command: str, value: str | bool | None = None) -> None:
        self._commands.put_nowait((command, value, time.monotonic(), time.time_ns()))

    def save_before_swap(self) -> Future[None]:
        saved: Future[None] = Future()
        self._commands.put_nowait(("swap", saved, time.monotonic(), time.time_ns()))
        return saved

    def close(self) -> None:
        self.request("close")
        self._worker.join()

    def available(self) -> bool:
        frame, robot = (self.frame() if self.frame is not None else None), self.robot()
        return self._gap(time.monotonic(), frame, robot) is None

    def _gap(self, now: float, frame: Frame | None, robot: RobotSample | None) -> str | None:
        if self.frame is not None and (frame is None or now - frame.captured_at > 2 * self.period):
            return "camera_unavailable"
        if robot is None or now - robot.captured_at > 2 * self.period or robot.suction_on is None:
            return "robot_unavailable"
        if frame is not None and abs(frame.captured_at - robot.captured_at) > self.period:
            return "camera_robot_skew"
        return None

    def _run(self) -> None:
        while True:
            timeout = max(0.0, self._next_tick - time.monotonic()) if self._episode else None
            closing = False
            saved = None
            try:
                try:
                    request = self._commands.get(timeout=timeout)
                except Empty:
                    request = None
                if request is None:
                    self._sample()
                    continue
                command, value, requested_at, unix_ns = request
                closing = command == "close"
                if command == "swap":
                    saved = value
                    self._handle("stop", None, requested_at, unix_ns)
                    saved.set_result(None)
                else:
                    self._handle(command, value, requested_at, unix_ns)
            except Exception as exc:
                episode, self._episode = self._episode, None
                partial = episode.path.name if episode and episode.path.exists() else None
                if episode is not None:
                    try:
                        episode.close()
                    except OSError:
                        LOG.exception("Could not close partial episode")
                LOG.exception("Recorder operation failed")
                if saved is not None:
                    saved.set_exception(exc)
                suffix = f" (partial: {partial})" if partial else ""
                self.status = replace(self.status, active=False, busy=False,
                                      message=f"Recording error: {exc}{suffix}")
            if closing:
                return

    def _handle(self, command: str, value: str | bool | None, at: float, unix_ns: int) -> None:
        episode = self._episode
        if command == "start" and episode is None and isinstance(value, str):
            if not value.strip() or not self.available():
                self.status = replace(self.status, message="Enter an instruction and wait for the recording devices")
                return
            self._episode = Episode(self.dataset, value.strip(), at, unix_ns)
            self._next_tick = at + self.period
            self.status = RecordingStatus(*self.dataset.summary(), active=True, message="Recording")
            LOG.info("Recording episode %04d", self.status.next_episode)
        elif episode is not None and command == "label" and isinstance(value, bool):
            episode.success = value
            self.status = replace(self.status, success=value)
        elif episode is not None and command in ("stop", "discard", "close"):
            self.status = replace(self.status, active=False, busy=True,
                                  message="Discarding…" if command == "discard" else "Saving…")
            if command == "discard" or episode.count == 0:
                episode.discard()
                message = "Episode discarded" if command == "discard" else "No samples saved"
            else:
                destination = episode.finish(at, self.settings)
                message = f"Saved {destination.name} ({episode.count} samples, {sum(episode.skipped.values())} skipped)"
                LOG.info("%s", message)
            self._episode = None
            self.status = RecordingStatus(*self.dataset.summary(), message=message)

    def _sample(self) -> None:
        episode = self._episode
        now = time.monotonic()
        late_ticks = max(0, math.floor((now - self._next_tick) / self.period))
        if late_ticks:
            episode.skipped["sampling_overrun"] += late_ticks
        self._next_tick += (late_ticks + 1) * self.period
        frame, robot = (self.frame() if self.frame is not None else None), self.robot()
        gap = self._gap(time.monotonic(), frame, robot)
        if gap is None:
            if frame is not None and frame.captured_at <= episode.last_frame_at:
                gap = "no_new_camera_frame"
            elif frame is not None and episode.camera_zoom is not None and frame.zoom != episode.camera_zoom:
                gap = "camera_zoom_changed"
            elif robot.captured_at <= episode.last_pose_at:
                gap = "no_new_robot_pose"
        if gap:
            episode.skipped[gap] += 1
            message = f"Waiting for fresh observations ({gap.replace('_', ' ')})"
        else:
            episode.append(time.monotonic(), frame, robot)
            message = "Recording"
        self.status = replace(self.status, frames=episode.count, message=message,
                              skipped=sum(episode.skipped.values()))
