"""
JESTER — monkey do / monkey follow
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import dearpygui.dearpygui as dpg

from robot import (
    NEUTRAL,
    TRAVEL_LIMIT_ALARMS,
    RobotController,
    RobotPose,
    find_dobot_ports,
    pair_leader_follower,
    print_serial_ports,
    list_serial_ports,
)

# Shared runtime (filled in main)
_state: dict = {}

TELEM_W = 320
BODY_GAP = 12
HEADER_BUDGET = 72
# Theme WindowPadding is (18, 16); keep a little extra for borders/scroll.
INNER_PAD_X = 48
INNER_PAD_Y = 28


def parse_args():
    p = argparse.ArgumentParser(description="JESTER — monkey do / monkey follow")
    p.add_argument("--list-ports", action="store_true")
    p.add_argument("--list-ports-json", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--leader", default=None)
    p.add_argument("--follower", default=None)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--no-home", action="store_true", help="Skip the startup moves to neutral")
    p.add_argument(
        "--external-leader", action="store_true",
        help="Read the leader over USB while an external controller moves it. Skips startup moves.",
    )
    p.add_argument("--robot", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--port", default=None, help=argparse.SUPPRESS)
    p.add_argument("--record", action="store_true", help="Record a real Dobot and webcam")
    p.add_argument("--dataset", type=Path, default=Path("dataset/yellow-on-red"),
                   help="Output directory (default: dataset/yellow-on-red)")
    p.add_argument("--with-camera", action="store_true", help="Include camera images in episodes")
    p.add_argument("--camera", type=int, default=0, help="Webcam index outside macOS")
    p.add_argument("--hikrobot", action="store_true", help="Record images from the Hikrobot USB camera")
    p.add_argument("--camera-name", help="macOS webcam name, or Hikrobot model or serial number")
    p.add_argument("--list-cameras-json", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--fps", type=int, default=10, choices=range(1, 16), metavar="1-15")
    p.add_argument("--camera-zoom", type=float, help="Initial digital zoom (1 to 4)")
    p.add_argument("--image-size", type=int, default=480, choices=(224, 480))
    p.add_argument("--camera-intrinsics", type=Path, help="JSON object with calibration for the saved image")
    args = p.parse_args()
    if args.camera_zoom is not None and not 1 <= args.camera_zoom <= 4:
        p.error("--camera-zoom must be between 1 and 4")
    if args.camera < 0:
        p.error("--camera must be a nonnegative webcam index")
    return args


def apply_xray_theme() -> None:
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (25, 25, 25, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (25, 25, 25, 255))
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg, (25, 25, 25, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (57, 57, 56, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (230, 230, 235, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TextDisabled, (110, 110, 120, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (37, 37, 37, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (42, 42, 50, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (52, 52, 60, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg, (18, 18, 22, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (18, 18, 22, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Button, (43, 43, 43, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (55, 55, 55, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (70, 70, 70, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Header, (43, 43, 43, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Separator, (57, 57, 56, 255))
            dpg.add_theme_color(dpg.mvThemeCol_PlotLines, (90, 230, 200, 255))
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 18, 16)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 10, 8)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 12, 8)
        with dpg.theme_component(dpg.mvPlot):
            dpg.add_theme_color(
                dpg.mvPlotCol_PlotBg, (10, 10, 12, 255), category=dpg.mvThemeCat_Plots
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_FrameBg, (18, 18, 22, 255), category=dpg.mvThemeCat_Plots
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisGrid, (40, 40, 48, 255), category=dpg.mvThemeCat_Plots
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_AxisText, (140, 140, 150, 255), category=dpg.mvThemeCat_Plots
            )
            dpg.add_theme_color(
                dpg.mvPlotCol_LegendBg, (18, 18, 22, 200), category=dpg.mvThemeCat_Plots
            )
    dpg.bind_theme(theme)

    with dpg.theme(tag="theme_do"):
        with dpg.theme_component(dpg.mvScatterSeries):
            dpg.add_theme_color(
                dpg.mvPlotCol_Line, (70, 160, 180, 255), category=dpg.mvThemeCat_Plots
            )
            dpg.add_theme_style(
                dpg.mvPlotStyleVar_Marker,
                dpg.mvPlotMarker_Circle,
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_style(
                dpg.mvPlotStyleVar_MarkerSize, 10, category=dpg.mvThemeCat_Plots
            )

    with dpg.theme(tag="theme_follow"):
        with dpg.theme_component(dpg.mvScatterSeries):
            dpg.add_theme_color(
                dpg.mvPlotCol_Line, (90, 230, 200, 255), category=dpg.mvThemeCat_Plots
            )
            dpg.add_theme_style(
                dpg.mvPlotStyleVar_Marker,
                dpg.mvPlotMarker_Circle,
                category=dpg.mvThemeCat_Plots,
            )
            dpg.add_theme_style(
                dpg.mvPlotStyleVar_MarkerSize, 10, category=dpg.mvThemeCat_Plots
            )

    with dpg.theme(tag="theme_suck_on"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (105, 74, 43, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (230, 90, 90, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (127, 88, 50, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255, 255))

    with dpg.theme(tag="theme_suck_off"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (43, 43, 43, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (55, 55, 55, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (140, 140, 150, 255))


def _fmt_pose(p: RobotPose) -> str:
    return f"X {p.x:6.1f}  Y {p.y:6.1f}  Z {p.z:5.1f}  R {p.r:5.1f}"


def toggle_suction() -> None:
    follower: RobotController = _state["follower"]
    follower.set_suck(not follower.sucking)
    _refresh_suction_button()


def _refresh_suction_button() -> None:
    follower: RobotController = _state["follower"]
    if follower.sucking:
        dpg.set_item_label("btn_suction", "Turn suction off  [S]")
        dpg.bind_item_theme("btn_suction", "theme_suck_on")
    else:
        dpg.set_item_label("btn_suction", "Turn suction on  [S]")
        dpg.bind_item_theme("btn_suction", "theme_suck_off")


def build_ui(leader_port: str, follower_port: str) -> None:
    with dpg.window(
        tag="main",
        label="JESTER",
        no_title_bar=True,
        no_move=True,
        no_resize=True,
        no_collapse=True,
        no_bring_to_front_on_focus=True,
        width=1180,
        height=740,
    ):
        with dpg.group(horizontal=True, tag="header"):
            dpg.add_text("JESTER", tag="title")
            dpg.add_spacer(width=12)
            dpg.add_text("Waiting for leader", color=(90, 230, 200), tag="follow_status")

        dpg.add_separator()
        dpg.add_spacer(height=6)

        with dpg.group(horizontal=True, tag="body"):
            with dpg.child_window(tag="panel_scope", width=780, height=620, border=True):
                dpg.add_text("XY position", color=(110, 110, 120))
                with dpg.plot(
                    tag="scope",
                    height=-1,
                    width=-1,
                    no_menus=True,
                    equal_aspects=True,
                ):
                    dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthEast)
                    dpg.add_plot_axis(dpg.mvXAxis, label="X mm", tag="scope_x")
                    dpg.set_axis_limits("scope_x", 100, 300)
                    with dpg.plot_axis(dpg.mvYAxis, label="Y mm", tag="scope_y"):
                        dpg.set_axis_limits("scope_y", -250, 250)
                        dpg.add_scatter_series(
                            [NEUTRAL.x], [NEUTRAL.y], label="neutral", tag="series_neutral"
                        )
                        dpg.add_scatter_series(
                            [NEUTRAL.x], [NEUTRAL.y], label="Leader", tag="series_do"
                        )
                        dpg.add_scatter_series(
                            [NEUTRAL.x], [NEUTRAL.y], label="Follower", tag="series_follow"
                        )
                        dpg.add_line_series(
                            [NEUTRAL.x, NEUTRAL.x],
                            [NEUTRAL.y, NEUTRAL.y],
                            label="link",
                            tag="series_link",
                        )
                dpg.bind_item_theme("series_do", "theme_do")
                dpg.bind_item_theme("series_follow", "theme_follow")

            dpg.add_spacer(width=BODY_GAP, tag="body_gap")

            with dpg.child_window(
                tag="panel_telem", width=TELEM_W, height=620, border=True
            ):
                dpg.add_spacer(height=4)

                dpg.add_text("Leader", color=(70, 160, 180))
                dpg.add_text(_fmt_pose(NEUTRAL), tag="txt_leader", color=(200, 210, 220))
                dpg.add_text(
                    leader_port.replace("/dev/", ""),
                    color=(90, 90, 100),
                    tag="txt_leader_port",
                )

                dpg.add_spacer(height=10)
                dpg.add_separator()
                dpg.add_spacer(height=10)

                dpg.add_text("Follower", color=(90, 230, 200))
                dpg.add_text(_fmt_pose(NEUTRAL), tag="txt_follow", color=(200, 210, 220))
                dpg.add_text(
                    follower_port.replace("/dev/", ""),
                    color=(90, 90, 100),
                    tag="txt_follow_port",
                )

                dpg.add_spacer(height=14)
                dpg.add_separator()
                dpg.add_spacer(height=10)

                dpg.add_text("Position error", color=(110, 110, 120))
                dpg.add_text("0.0 mm", tag="txt_delta", color=(90, 230, 200))

                dpg.add_spacer(height=8)
                dpg.add_text("Height", color=(110, 110, 120))
                dpg.add_text("Leader", color=(185, 185, 178))
                dpg.add_slider_float(
                    tag="slider_z_leader",
                    label="",
                    default_value=NEUTRAL.z,
                    min_value=-40,
                    max_value=140,
                    width=-1,
                    no_input=True,
                )
                dpg.add_text("Follower", color=(185, 185, 178))
                dpg.add_slider_float(
                    tag="slider_z_follow",
                    label="",
                    default_value=NEUTRAL.z,
                    min_value=-40,
                    max_value=140,
                    width=-1,
                    no_input=True,
                )

                dpg.add_spacer(height=18)
                dpg.add_button(
                    tag="btn_suction",
                    label="Turn suction on  [S]",
                    width=-1,
                    height=48,
                    callback=lambda: toggle_suction(),
                )
                dpg.bind_item_theme("btn_suction", "theme_suck_off")


                dpg.add_spacer(height=12)
                dpg.add_text("Q  Quit", color=(80, 80, 90))

    with dpg.handler_registry():
        dpg.add_key_press_handler(dpg.mvKey_Q, callback=lambda: dpg.stop_dearpygui())
        dpg.add_key_press_handler(dpg.mvKey_S, callback=lambda: toggle_suction())


def layout_for_viewport(width: int, height: int) -> None:
    """Fit scope + telemetry inside the primary window (never overflow)."""
    if width < 200 or height < 200:
        return

    inner_w = max(480, width - INNER_PAD_X)
    content_h = max(360, height - HEADER_BUDGET - INNER_PAD_Y)

    # Cap telemetry so scope always keeps room; remainder goes to scope.
    telem_w = min(TELEM_W, max(260, inner_w // 3))
    scope_w = inner_w - telem_w - BODY_GAP
    if scope_w < 360:
        # Prefer shrinking telem over overflowing the window.
        telem_w = max(240, inner_w - BODY_GAP - 360)
        scope_w = inner_w - telem_w - BODY_GAP

    dpg.configure_item("panel_scope", width=scope_w, height=content_h)
    dpg.configure_item("panel_telem", width=telem_w, height=content_h)
    dpg.configure_item("body_gap", width=BODY_GAP)


def on_viewport_resize(_sender, app_data) -> None:
    # Prefer the primary window's actual rect — viewport client can be wider
    # than the padded content area, which was clipping telemetry.
    size = dpg.get_item_rect_size("main")
    if size and size[0] >= 200 and size[1] >= 200:
        layout_for_viewport(int(size[0]), int(size[1]))
        return
    w = dpg.get_viewport_client_width()
    h = dpg.get_viewport_client_height()
    if isinstance(app_data, (list, tuple)) and len(app_data) >= 2:
        w = w or int(app_data[0])
        h = h or int(app_data[1])
    layout_for_viewport(w, h)


def update_ui(lp: RobotPose, fp: RobotPose, err: float) -> None:
    dpg.set_value("series_do", [[lp.x], [lp.y]])
    dpg.set_value("series_follow", [[fp.x], [fp.y]])
    dpg.set_value("series_neutral", [[NEUTRAL.x], [NEUTRAL.y]])
    dpg.set_value("series_link", [[lp.x, fp.x], [lp.y, fp.y]])
    dpg.set_value("txt_leader", _fmt_pose(lp))
    dpg.set_value("txt_follow", _fmt_pose(fp))
    dpg.set_value("txt_delta", f"{err:5.1f} mm")
    dpg.set_value("slider_z_leader", lp.z)
    dpg.set_value("slider_z_follow", fp.z)
    if err < 8:
        dpg.configure_item("txt_delta", color=(90, 230, 200))
    elif err < 25:
        dpg.configure_item("txt_delta", color=(80, 180, 255))
    else:
        dpg.configure_item("txt_delta", color=(90, 90, 255))


def update_tracking(
    leader: RobotController, follower: RobotController
) -> RobotPose:
    sample = leader.read_pose()
    leader_alarms = leader.poll_alarms()
    follower_alarms = follower.poll_alarms()
    if sample is None:
        follower.follow_status = "Leader pose unavailable"
    elif leader_alarms is None or follower_alarms is None:
        follower.follow_status = "Alarm status unavailable"
    elif any(alarm not in TRAVEL_LIMIT_ALARMS for alarm in leader_alarms):
        codes = ", ".join(f"0x{alarm:02X}" for alarm in leader_alarms)
        follower.follow_status = f"Leader alarm {codes}"
    elif not sample.in_follow_workspace():
        follower.follow_status = "Workspace limit — bring leader back"
    else:
        follower.follow_jester(sample)
        return sample

    return leader.actual


def run_recorder(args, follower: RobotController, leader: RobotController | None = None) -> None:
    try:
        from recorder.episodes import Dataset, Recorder
        from recorder.jester import RobotFeed
        from recorder.sources import Camera
        from recorder.ui import run_gui
    except ModuleNotFoundError as exc:
        if exc.name == "cv2":
            raise RuntimeError("Install the recorder dependencies with uv sync --extra recorder") from exc
        raise

    intrinsics = None
    if args.camera_intrinsics:
        intrinsics = json.loads(args.camera_intrinsics.read_text(encoding="utf-8"))
        if not isinstance(intrinsics, dict):
            raise ValueError("Camera intrinsics must be a JSON object")
        json.dumps(intrinsics, allow_nan=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dataset = Dataset(args.dataset)
    previous = dataset.last_saved_metadata()
    camera_backend = "hikrobot_mvs" if args.hikrobot else None
    camera_zoom = args.camera_zoom or 1.0
    saved_zoom = previous.get("camera_zoom")
    if (args.camera_zoom is None and previous.get("camera_backend") == camera_backend
            and isinstance(saved_zoom, (int, float)) and 1 <= saved_zoom <= 4):
        camera_zoom = saved_zoom
    camera = None
    if args.hikrobot:
        from recorder.hikrobot_camera import MODEL
        camera = Camera(args.camera, args.image_size, name=args.camera_name or MODEL, hikrobot=True, zoom=camera_zoom)
    elif args.with_camera:
        camera = Camera(args.camera, args.image_size, external=sys.platform == "darwin", name=args.camera_name, zoom=camera_zoom)
    track = None
    if leader is not None:
        def track(current_leader, current_follower):
            return update_tracking(current_leader, current_follower)

    robot = RobotFeed(follower, track, leader=leader, external_leader=args.external_leader)
    recorder = Recorder(
        dataset, args.fps, (lambda: camera.latest) if camera is not None else None, lambda: None if robot.swap_pending.is_set() else robot.latest,
        {
            "source": "hardware",
            "motion_source": "jester" if leader is not None else "external",
            "camera_index": args.camera if camera is not None and not (camera.external or camera.hikrobot) else None,
            "camera_name": camera.name if camera is not None else None,
            "camera_backend": camera_backend,
            "camera_intrinsics": intrinsics,
            "camera_calibration_zoom": round(args.camera_zoom or 1.0, 2) if camera is not None else None,
            "image_size": [args.image_size, args.image_size] if camera is not None else None,
        },
    )
    run_gui(camera, robot, recorder, apply_xray_theme, instruction=previous.get("instruction"))


def main() -> None:
    args = parse_args()
    if args.list_cameras_json:
        if sys.platform != "darwin":
            print("null")
        else:
            from recorder.macos_camera import external_cameras
            try:
                print(json.dumps(external_cameras()))
            except OSError as exc:
                raise SystemExit(str(exc)) from exc
        return
    if args.list_ports_json:
        candidates = set(find_dobot_ports())
        rows = list_serial_ports()
        devices = {row["device"] for row in rows}
        print(json.dumps([
            {"device": row["device"], "description": row["description"]}
            for row in rows
            if (row["device"] in candidates or "USB VID:PID" in row["hwid"].upper())
            and not (row["device"].startswith("/dev/tty.")
                     and row["device"].replace("/dev/tty.", "/dev/cu.", 1) in devices)
        ]))
        return
    if args.list_ports:
        print_serial_ports()
        return
    if args.record and not (args.leader or args.swap or args.external_leader):
        port = args.follower
        if port is None:
            ports = find_dobot_ports()
            if len(ports) != 1:
                raise SystemExit(
                    "Connect one Dobot Magician or select its port with --follower. "
                    "Run uv run python main.py --list-ports to see available ports."
                )
            port = ports[0]
        follower = RobotController(port, name="Dobot", initialize_motion=False)
        try:
            run_recorder(args, follower)
        finally:
            follower.close()
        return

    leader_port, follower_port = pair_leader_follower(
        args.leader, args.follower, swap=args.swap
    )
    print("JESTER — monkey do / monkey follow")
    print(f"  Leader  (do):     {leader_port}")
    print(f"  Primary (follow): {follower_port}")

    leader = RobotController(
        leader_port, name="leader", velocity=80.0, acceleration=80.0,
        read_only=args.external_leader,
    )
    follower = RobotController(
        follower_port, name="primary", velocity=150.0, acceleration=150.0
    )
    _state["leader"] = leader
    _state["follower"] = follower

    skip_neutral = args.no_home or args.external_leader
    if not skip_neutral:
        try:
            for robot in (leader, follower):
                alarms = robot.poll_alarms()
                if alarms != ():
                    raise RuntimeError(f"{robot.port} has alarms or no alarm reply ({alarms}).")
            print("Moving both Magicians to the home pose.")
            leader.go_neutral()
            follower.go_neutral()
        except Exception as e:
            leader.close()
            follower.close()
            raise SystemExit(f"Startup home move stopped. {e}") from e
    if args.external_leader:
        print("External leader controller enabled. Reading leader pose over USB.")

    if args.record:
        try:
            run_recorder(args, follower, leader)
        finally:
            leader.close()
            follower.close()
        return

    tick = 0
    last_status = None

    dpg.create_context()
    apply_xray_theme()
    build_ui(leader_port, follower_port)
    dpg.create_viewport(
        title="JESTER",
        width=1180,
        height=740,
        min_width=760,
        min_height=520,
        resizable=True,
        clear_color=(25, 25, 25),
    )
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    dpg.set_viewport_resize_callback(on_viewport_resize)
    layout_for_viewport(1180, 740)
    layout_for_viewport(
        dpg.get_viewport_client_width() or 1180,
        dpg.get_viewport_client_height() or 740,
    )

    try:
        while dpg.is_dearpygui_running():
            if tick < 2:
                on_viewport_resize(None, None)
            lp = update_tracking(leader, follower)
            if follower.follow_status != last_status:
                last_status = follower.follow_status
                print(f"[tracking] {last_status}")
                dpg.set_value("follow_status", last_status)
            tick += 1
            if tick % 6 == 0:
                follower.read_pose()
            fp = follower.actual
            err = math.sqrt(
                (lp.x - fp.x) ** 2 + (lp.y - fp.y) ** 2 + (lp.z - fp.z) ** 2
            )
            update_ui(lp, fp, err)
            dpg.render_dearpygui_frame()
    finally:
        leader.close()
        follower.close()
        dpg.destroy_context()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal: {e}", file=sys.stderr)
        raise
