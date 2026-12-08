"""Snapshots shared with the recorder. Each source has a single producer."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from threading import Event, Thread

import cv2
import numpy as np

LOG = logging.getLogger(__name__)
MIN_ZOOM, MAX_ZOOM = 1.0, 4.0

Cartesian = tuple[float, float, float, float]
Joints = tuple[float, float, float, float]


@dataclass(frozen=True)
class MotionCommand:
    target: Cartesian
    acknowledged_at: float
    sequence: int


@dataclass(frozen=True)
class RobotSample:
    captured_at: float
    pose: Cartesian
    joints: Joints | None
    suction_on: bool | None
    suction_on_since: float | None
    suction_changed_at: float | None
    motion: MotionCommand | None
    gripper_closed: bool | None = None


@dataclass(frozen=True)
class Frame:
    captured_at: float
    bgr: np.ndarray
    zoom: float = 1.0


class Camera:
    def __init__(self, index: int, size: int, *, external: bool = False, name: str | None = None,
                 hikrobot: bool = False, zoom: float = 1.0) -> None:
        self.index = index
        self.external = external
        self.hikrobot = hikrobot
        self.name = name
        self.size = size
        self._latest: Frame | None = None
        self.zoom = MIN_ZOOM
        self.set_zoom(zoom)
        self.status = "Opening camera"
        self._stop = Event()
        self._thread = Thread(target=self._run, name="camera", daemon=True)

    @property
    def latest(self) -> Frame | None:
        frame = self._latest
        return frame if frame is not None and frame.zoom == self.zoom else None

    def set_zoom(self, value: float) -> None:
        if math.isfinite(value):
            self.zoom = round(min(MAX_ZOOM, max(MIN_ZOOM, value)), 2)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)
        if self._thread.is_alive():
            LOG.warning("Camera backend is still waiting for a read to return")

    def _run(self) -> None:
        if self.hikrobot or self.external:
            self._run_external()
            return
        while not self._stop.is_set():
            capture = cv2.VideoCapture()
            try:
                if not capture.open(self.index):
                    raise OSError(f"Cannot open camera {self.index}")
                while not self._stop.is_set():
                    ok, image = capture.read()
                    captured_at = time.monotonic()
                    if not ok:
                        raise OSError(f"Camera {self.index} stopped delivering frames")
                    self._latest = self._frame(captured_at, image)
                    if self.status != "Camera live":
                        LOG.info("Camera %s is delivering frames", self.index)
                        self.status = "Camera live"
            except (OSError, cv2.error) as exc:
                self._latest = None
                if self.status != str(exc):
                    LOG.warning("%s", exc)
                    self.status = str(exc)
            finally:
                capture.release()
            self._stop.wait(1)

    def _run_external(self) -> None:
        if self.hikrobot:
            from .hikrobot_camera import capture_frames

            def frames():
                for captured_at, image in capture_frames(self.name, self._stop):
                    yield self._frame(captured_at, image)
        else:
            from .macos_camera import capture_frames as capture_webcam

            def frames():
                for image in capture_webcam(self.name, self.size, self._stop):
                    yield self._frame(time.monotonic(), image)

        while not self._stop.is_set():
            try:
                for frame in frames():
                    self._latest = frame
                    self.status = "Hikrobot camera live" if self.hikrobot else "External camera live"
            except OSError as exc:
                self._latest = None
                if self.status != str(exc):
                    LOG.warning("%s", exc)
                    self.status = str(exc)
            self._stop.wait(1)

    def _frame(self, captured_at: float, image: np.ndarray) -> Frame:
        zoom = self.zoom
        return Frame(captured_at, self._letterbox(image, zoom), zoom)

    def _letterbox(self, image: np.ndarray, zoom: float) -> np.ndarray:
        height, width = image.shape[:2]
        extent = max(1, round(max(height, width) / zoom))
        cropped_width, cropped_height = min(width, extent), min(height, extent)
        left, top = (width - cropped_width) // 2, (height - cropped_height) // 2
        image = image[top:top + cropped_height, left:left + cropped_width]
        width, height = cropped_width, cropped_height
        scale = self.size / extent
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR)
        x, y = (self.size - w) // 2, (self.size - h) // 2
        output = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        output[y:y + h, x:x + w] = resized
        return output
