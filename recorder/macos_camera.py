"""Discover and open an external AVFoundation camera by name."""

import os
import re
import select
import shutil
import subprocess
import time

import numpy as np


def _ffmpeg() -> str:
    for path in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if path and os.access(path, os.X_OK):
            return path
    raise OSError("Install FFmpeg to use an external camera on macOS.")


def external_cameras() -> list[str]:
    try:
        result = subprocess.run(
            [_ffmpeg(), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=5,
        )
    except subprocess.TimeoutExpired as exc:
        raise OSError("Camera discovery timed out.") from exc
    video = result.stderr.partition("AVFoundation video devices:")[2].partition("AVFoundation audio devices:")[0]
    names = re.findall(r"\[\d+\]\s+([^\r\n]+)", video)
    return [
        name for name in names
        if names.count(name) == 1 and ":" not in name
        and not any(other != name and other.startswith(name) for other in names)
        and not name.casefold().startswith(("facetime", "capture screen", "default", "none"))
        and not name[0].isdigit()
        and "built-in" not in name.casefold()
        and "macbook" not in name.casefold()
    ]


def capture_frames(name: str | None, size: int, stop):
    cameras = external_cameras()
    if name is None and len(cameras) == 1:
        name = cameras[0]
    if name not in cameras:
        if cameras and name is None:
            raise OSError("Select an external camera in Connections.")
        raise OSError(f"External camera unavailable: {name}" if name else "No external camera found.")
    filters = f"scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
    with subprocess.Popen(
        [_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
         "-framerate", "30", "-i", f"{name}:none", "-vf", filters,
         "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
        stdout=subprocess.PIPE,
    ) as process:
        try:
            fd = process.stdout.fileno()
            frame_size = size * size * 3
            buffer = bytearray()
            deadline = time.monotonic() + 5
            while not stop.is_set():
                if not select.select([fd], [], [], 0.2)[0]:
                    if time.monotonic() > deadline:
                        raise OSError(f"No frames from {name}. Check camera access and the USB connection.")
                    continue
                chunk = os.read(fd, frame_size - len(buffer))
                if not chunk:
                    raise OSError(f"Cannot read {name}. Check camera access and the USB connection.")
                buffer.extend(chunk)
                if len(buffer) == frame_size:
                    yield np.frombuffer(buffer, dtype=np.uint8).reshape(size, size, 3)
                    buffer = bytearray()
                    deadline = time.monotonic() + 2
        finally:
            if process.poll() is None:
                process.kill()
