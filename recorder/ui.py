"""Recorder controls in the existing Dear PyGui application."""

from __future__ import annotations

import signal
import time
from pathlib import Path

import dearpygui.dearpygui as dpg
import numpy as np

from .episodes import Recorder
from .jester import RobotFeed
from .sources import Camera, MAX_ZOOM, MIN_ZOOM

PRESETS = (
    "Pick up the yellow block and place it on top of the red block",
    "Pick up the red block",
    "Place the blue block next to the green one",
    "Move the block into the tray",
)


def _build(
    camera: Camera | None, texture: np.ndarray | None, recorder: Recorder, robot: RobotFeed, directory: Path, instruction: str,
) -> None:
    def start_or_stop() -> None:
        if robot.swap_pending.is_set():
            return
        if recorder.status.active:
            recorder.request("stop")
        elif dpg.is_item_enabled("episode_button"):
            if camera is not None:
                dpg.disable_item("camera_zoom")
            recorder.request("start", dpg.get_value("instruction"))

    def suction() -> None:
        if not robot.swap_pending.is_set() and not robot.toggle_pending.is_set():
            robot.toggle_suction()

    def change_zoom(_sender, value):
        if dpg.is_item_enabled("camera_zoom") and not (recorder.status.active or recorder.status.busy):
            camera.set_zoom(value)
        dpg.set_value("camera_zoom", camera.zoom)

    def use_example(_sender, value):
        dpg.set_value("instruction", value)
        dpg.set_value("preset", "")

    if camera is not None:
        with dpg.texture_registry():
            dpg.add_raw_texture(camera.size, camera.size, texture.reshape(-1),
                                format=dpg.mvFormat_Float_rgba, tag="overhead")

    with dpg.window(tag="recorder", label="JESTER Recorder"):
        with dpg.group(horizontal=True):
            if camera is not None:
                with dpg.group():
                    with dpg.group(horizontal=True):
                        dpg.add_text("Camera", color=(185, 185, 178))
                        dpg.add_input_float(
                            label="Zoom", tag="camera_zoom", width=125, default_value=camera.zoom,
                            format="%.2fx", min_value=MIN_ZOOM, max_value=MAX_ZOOM,
                            min_clamped=True, max_clamped=True, step=0.1, on_enter=True,
                            callback=change_zoom,
                        )
                    dpg.add_image("overhead", width=480, height=480)
                    dpg.add_text("Opening camera", tag="camera_status", wrap=475)
                    dpg.add_text(f"Save to {directory}", color=(185, 185, 178), wrap=475)
            with dpg.child_window(width=-1, height=-1, border=False):
                dpg.add_text("Suction: waiting for Dobot", tag="suction_state")
                dpg.add_button(tag="btn_suction", label="Turn suction off  [F9]",
                               width=-1, height=48, callback=suction)
                dpg.add_text("", tag="suction_error", color=(255, 150, 150), wrap=285, show=False)
                dpg.add_separator()
                dpg.add_text("", tag="episode_status")
                dpg.add_text("", tag="dataset_stats", color=(185, 185, 178))
                if camera is None:
                    dpg.add_text(f"Save to {directory}", color=(185, 185, 178), wrap=285)
                dpg.add_separator()
                dpg.add_text("Instruction")
                dpg.add_input_text(tag="instruction", default_value=instruction,
                                   width=-1, multiline=True, height=55)
                # Reset to the menu label so the same example can be picked again.
                dpg.add_combo(("", *PRESETS), tag="preset", label="Examples", width=225,
                              callback=use_example)
                dpg.add_button(tag="episode_button", label="Record  [F8]",
                               width=-1, height=38, callback=start_or_stop)
                with dpg.group(horizontal=True):
                    dpg.add_button(tag="success", label="Success", callback=lambda: recorder.request("label", True))
                    dpg.add_button(tag="failure", label="Failure", callback=lambda: recorder.request("label", False))
                    dpg.add_button(tag="discard", label="Discard take", callback=lambda: recorder.request("discard"))
                dpg.add_text("", tag="recording_message", wrap=285)
                dpg.add_separator()
                if robot.leader is not None:
                    dpg.add_text("", tag="robot_roles", wrap=365)
                    with dpg.group(horizontal=True):
                        dpg.add_button(label="Swap roles", tag="swap_robots",
                                       callback=lambda: robot.request_swap(recorder.save_before_swap))
                        dpg.add_button(label="Resume tracking", tag="resume_tracking",
                                       callback=lambda: robot.tracking_paused.clear(), enabled=False)
                    dpg.add_text("", tag="swap_error", color=(255, 150, 150), wrap=365, show=False)
                else:
                    dpg.add_text("Dobot")
                dpg.add_text("", tag="robot_status", wrap=285)
                dpg.add_text("", tag="robot_pose")
                dpg.add_text("", tag="robot_joints")

    with dpg.handler_registry():
        dpg.add_key_press_handler(dpg.mvKey_F8, callback=start_or_stop)
        dpg.add_key_press_handler(dpg.mvKey_F9, callback=suction)


def _update(camera: Camera | None, recorder: Recorder, robot: RobotFeed) -> None:
    status = recorder.status
    swapping = robot.swap_pending.is_set()
    if robot.leader is not None:
        leader, follower = robot.leader.port, robot.follower.port
        if not swapping and not status.active and not status.busy:
            recorder.settings["leader_port"] = leader
            recorder.settings["follower_port"] = follower
        dpg.set_value("robot_roles", f"Leader   {leader}\nFollower   {follower}")
        dpg.configure_item("swap_robots", enabled=not swapping,
                           label="Swapping roles…" if swapping else "Swap roles")
        dpg.configure_item("resume_tracking", enabled=robot.tracking_paused.is_set() and not swapping)
        dpg.set_value("swap_error", robot.swap_error or "")
        dpg.configure_item("swap_error", show=robot.swap_error is not None)
    episode = f"Episode {status.next_episode:04d}"
    if status.active:
        episode += "  (recording)"
    dpg.set_value("episode_status", episode)
    dpg.configure_item("episode_status", color=(238, 181, 108) if status.active else (235, 235, 232))
    stats = f"{status.saved} saved"
    if status.labeled:
        stats += f"   {status.successes}/{status.labeled} successful"
    dpg.set_value("dataset_stats", stats)
    message = status.message
    if status.active:
        outcome = {True: "   Success", False: "   Failure", None: ""}[status.success]
        message = f"{status.frames} samples   {status.skipped} skipped{outcome}"
        if status.message != "Recording":
            message += f"\n{status.message}"
    dpg.set_value("recording_message", message)
    dpg.configure_item("episode_button", label="Stop and save  [F8]" if status.active else "Record  [F8]",
                       enabled=not swapping and (status.active or (not status.busy and recorder.available()
                                                  and bool(dpg.get_value("instruction").strip()))))
    for tag in ("success", "failure", "discard"):
        dpg.configure_item(tag, enabled=status.active and not swapping)
    for tag in ("instruction", "preset"):
        dpg.configure_item(tag, enabled=not status.active and not status.busy)

    suction = robot.suction_on
    pending = robot.toggle_pending.is_set()
    state = {True: "On", False: "Off", None: "Unknown"}[suction]
    dpg.set_value("suction_state", f"Suction: {state}")
    label = "Turn suction on  [F9]" if suction is False else "Turn suction off  [F9]"
    dpg.configure_item("btn_suction", label="Switching suction…" if pending else label,
                       enabled=not pending and not swapping)
    dpg.bind_item_theme("btn_suction", "theme_suck_on" if suction else "theme_suck_off")
    dpg.set_value("suction_error", robot.suction_error or "")
    dpg.configure_item("suction_error", show=robot.suction_error is not None)

    now = time.monotonic()
    if camera is not None:
        dpg.configure_item("camera_zoom", enabled=not (swapping or status.active or status.busy))
        frame = camera.latest
        camera_status = camera.status
        if frame is not None and now - frame.captured_at > 2 * recorder.period:
            camera_status = "Camera stopped sending frames"
        dpg.set_value("camera_status", camera_status)
    sample = robot.latest
    if sample is None or now - sample.captured_at > 2 * recorder.period:
        dpg.set_value("robot_status", "Waiting for Dobot pose" if sample is not None else robot.status)
        dpg.set_value("robot_pose", "")
        dpg.set_value("robot_joints", "")
    else:
        x, y, z, rotation = sample.pose
        dpg.set_value("robot_status", robot.status)
        dpg.set_value("robot_pose", f"X {x:.1f}   Y {y:.1f}   Z {z:.1f} mm\nR {rotation:.1f}°")
        joint_text = "   ".join(f"J{i} {joint:.1f}°" for i, joint in enumerate(sample.joints or (), 1))
        dpg.set_value("robot_joints", joint_text)


def run_gui(camera: Camera | None, robot: RobotFeed, recorder: Recorder, apply_theme,
            *, instruction: str | None = None) -> None:
    stopping = False

    def request_shutdown(_signum, _frame):
        nonlocal stopping
        stopping = True

    previous_handlers = {sig: signal.signal(sig, request_shutdown) for sig in (signal.SIGINT, signal.SIGTERM)}
    texture = None
    if camera is not None:
        texture = np.zeros((camera.size, camera.size, 4), dtype=np.float32)
        texture[:, :, 3] = 1
        camera.start()
    robot.start()
    dpg.create_context()
    try:
        # Callbacks and widget updates stay on the main thread.
        dpg.configure_app(manual_callback_management=True)
        apply_theme()
        _build(camera, texture, recorder, robot, recorder.dataset.directory, instruction or PRESETS[0])
        dpg.create_viewport(title="JESTER Recorder", width=915 if camera else 445, height=730 if robot.leader else (665 if camera else 625),
                            min_width=880 if camera else 410, min_height=550)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("recorder", True)
        shown_at = None
        while not stopping and dpg.is_dearpygui_running():
            dpg.run_callbacks(dpg.get_callback_queue())
            if camera is not None:
                frame = camera.latest
                fresh = frame is not None and time.monotonic() - frame.captured_at <= 2 * recorder.period
                if fresh and frame.captured_at != shown_at:
                    np.multiply(frame.bgr[:, :, ::-1], 1 / 255, out=texture[:, :, :3], dtype=np.float32)
                    shown_at = frame.captured_at
                elif not fresh and shown_at is not None:
                    texture[:, :, :3] = 0
                    shown_at = None
            _update(camera, recorder, robot)
            dpg.render_dearpygui_frame()
    finally:
        robot.stop()
        recorder.close()
        robot.join()
        if camera is not None:
            camera.close()
        dpg.destroy_context()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
