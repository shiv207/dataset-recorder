"""Dobot Magician serial helpers — JESTER protocol (monkey do · monkey follow)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from serial.tools import list_ports

from pydobot import Dobot
from pydobot.enums import PTPMode

X_MIN, X_MAX = 120.0, 300.0
Y_MIN, Y_MAX = -250.0, 250.0
Z_MIN, Z_MAX = -40.0, 140.0
MAX_FOLLOW_REACH_MM = 315.0
# Leave 2 degrees inside the Magician's published joint travel limits.
FOLLOW_JOINT_LIMITS = ((-88.0, 88.0), (2.0, 83.0), (-8.0, 88.0), (-88.0, 88.0))
TRAVEL_LIMIT_ALARMS = range(0x40, 0x4A)
PATH_LIMIT_ALARMS = {0x11, 0x12, 0x21, 0x22}

# Avoid retrying a failed path because of sensor noise.
RECOVERY_DELTA_MM = 2.0


@dataclass
class RobotPose:
    x: float
    y: float
    z: float
    r: float
    j1: float = 0.0
    j2: float = 0.0
    j3: float = 0.0
    j4: float = 0.0

    def cartesian(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.z, self.r

    def joints(self) -> tuple[float, float, float, float]:
        return self.j1, self.j2, self.j3, self.j4

    def in_follow_workspace(self) -> bool:
        return (
            X_MIN <= self.x <= X_MAX
            and Y_MIN <= self.y <= Y_MAX
            and Z_MIN <= self.z <= Z_MAX
            and math.hypot(self.x, self.y) <= MAX_FOLLOW_REACH_MM
            and math.isfinite(self.r)
            and all(
                low <= joint <= high
                for joint, (low, high) in zip(
                    (self.j1, self.j2, self.j3, self.j4), FOLLOW_JOINT_LIMITS
                )
            )
        )

    def differs_for_recovery(self, other: RobotPose | None) -> bool:
        return (
            other is None
            or math.dist((self.x, self.y, self.z), (other.x, other.y, other.z))
            >= RECOVERY_DELTA_MM
            or abs(self.r - other.r) >= 1.0
        )


# Comfortable centered Magician pose — both arms sync here at launch.
NEUTRAL = RobotPose(x=200.0, y=0.0, z=50.0, r=0.0)


def list_serial_ports() -> list[dict]:
    return [
        {
            "device": p.device,
            "description": p.description or "",
            "hwid": p.hwid or "",
        }
        for p in list_ports.comports()
    ]


def print_serial_ports() -> None:
    rows = list_serial_ports()
    if not rows:
        print("No serial ports found.")
        return
    print("Serial ports:")
    for r in rows:
        d, blob = r["device"].lower(), f"{r['description']} {r['hwid']}".lower()
        tag = ""
        if "usbserial" in d or "1a86:" in blob or "cp210" in blob:
            tag = "  ← Dobot dongle"
        elif "bluetooth" in d or "airdop" in d:
            tag = "  (ignore)"
        print(f"  {r['device']}{tag}")


def find_dobot_ports() -> list[str]:
    skip = ("bluetooth", "debug-console", "wlan", "airdop", "iphone", "incoming")
    scored: list[tuple[int, str]] = []
    for r in list_serial_ports():
        d = r["device"]
        low = d.lower()
        blob = f"{r['description']} {r['hwid']}".lower()
        if any(s in low for s in skip):
            continue
        s = 0
        if "cu." in low:
            s += 15
        if "usbserial" in low:
            s += 60
        if "1a86:" in blob or "cp210" in blob or "usbmodem" in low:
            s += 40
        if s >= 40:
            scored.append((s, d))
    scored.sort(key=lambda t: (-t[0], t[1]))
    out: list[str] = []
    seen = set()
    for _, d in scored:
        key = d.replace("/dev/tty.", "/dev/cu.")
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def pair_leader_follower(
    leader_port: str | None,
    follower_port: str | None,
    swap: bool = False,
) -> tuple[str, str]:
    if leader_port and follower_port:
        return (follower_port, leader_port) if swap else (leader_port, follower_port)

    ports = find_dobot_ports()
    if leader_port and not follower_port:
        rest = [p for p in ports if p != leader_port]
        if not rest:
            raise RuntimeError("Need a second Dobot USB port for the follower.")
        follower_port = rest[0]
        return (follower_port, leader_port) if swap else (leader_port, follower_port)
    if follower_port and not leader_port:
        rest = [p for p in ports if p != follower_port]
        if not rest:
            raise RuntimeError("Need a second Dobot USB port for the leader.")
        leader_port = rest[0]
        return (follower_port, leader_port) if swap else (leader_port, follower_port)

    if len(ports) < 2:
        raise RuntimeError(
            f"Need 2 Dobot USB dongles (found {len(ports)}: {ports}). "
            "Run: uv run python main.py --list-ports"
        )
    leader, follower = ports[0], ports[1]
    if swap:
        leader, follower = follower, leader
    return leader, follower


class RobotController:
    def __init__(
        self,
        port: str,
        name: str = "dobot",
        velocity: float = 120.0,
        acceleration: float = 120.0,
        *,
        read_only: bool = False,
        initialize_motion: bool = True,
    ) -> None:
        self.port = port
        self.name = name
        self._last_move_t = 0.0
        self._interval = 0.06
        self._last_cmd: RobotPose | None = None
        self.last_motion: tuple[tuple[float, float, float, float], float, int] | None = None
        self._pending_move: int | None = None
        self._recovery_target: RobotPose | None = None
        self._last_alarm_poll = float("-inf")
        self.alarms: tuple[int, ...] | None = None
        self.follow_status = "Waiting for leader"
        self._sucking = False
        self.gripper_closed: bool | None = None
        self._device = Dobot(port=port, verbose=False, read_only=read_only,
                             initialize_motion=initialize_motion)
        time.sleep(0.25)
        if not read_only and initialize_motion:
            try:
                self._device.speed(velocity=velocity, acceleration=acceleration)
            except Exception:
                pass
        self.actual = self._read_pose_or_fail()
        print(f"[{name}] connected {port}")

    def finish_pending_move(self) -> None:
        if self._pending_move is not None:
            self._device.wait_for_command(self._pending_move)
            self._pending_move = None

    def promote_to_follower(self, *, external_leader: bool) -> None:
        if external_leader:
            self._device.set_read_only(False)
            try:
                self._device.initialize_motion()
            except Exception:
                self._device.set_read_only(True)
                raise
        self._last_cmd = None
        self._recovery_target = None
        self.last_motion = None

    def demote_to_leader(self, *, external_leader: bool) -> None:
        if external_leader:
            self._device.set_read_only(True)

    def _read_pose_or_fail(self) -> RobotPose:
        last = None
        for _ in range(5):
            try:
                x, y, z, r, j1, j2, j3, j4 = self._device.pose()
                return RobotPose(x, y, z, r, j1, j2, j3, j4)
            except Exception as e:
                last = e
                time.sleep(0.2)
        raise RuntimeError(f"[{self.name}] cannot read pose: {last}")

    def read_pose(self) -> RobotPose | None:
        try:
            x, y, z, r, j1, j2, j3, j4 = self._device.pose()
            self.actual = RobotPose(x, y, z, r, j1, j2, j3, j4)
        except Exception:
            return None
        return self.actual

    def poll_alarms(self) -> tuple[int, ...] | None:
        now = time.monotonic()
        if now - self._last_alarm_poll >= 0.5:
            self._last_alarm_poll = now
            try:
                self.alarms = self._device.alarms()
            except Exception as e:
                if self.alarms is not None:
                    print(f"[{self.name}] cannot read alarms: {e}")
                self.alarms = None
        return self.alarms

    def go_neutral(self) -> None:
        """Move to the shared starting position."""
        print(
            f"[{self.name}] → neutral "
            f"X{NEUTRAL.x:.0f} Y{NEUTRAL.y:.0f} Z{NEUTRAL.z:.0f}"
        )
        try:
            self._device.speed(velocity=60.0, acceleration=60.0)
        except Exception:
            pass
        self._queue_motion(NEUTRAL)
        self._device.wait_for_command(self._pending_move)
        self._pending_move = None
        time.sleep(0.3)
        self.actual = self._read_pose_or_fail()
        if (
            math.dist(self.actual.cartesian()[:3], NEUTRAL.cartesian()[:3]) > 1.0
            or abs(self.actual.r - NEUTRAL.r) > 1.0
        ):
            raise RuntimeError(f"[{self.name}] home pose not reached: {self.actual.cartesian()}")
        self._last_cmd = self.actual
        try:
            self._device.speed(velocity=150.0, acceleration=150.0)
        except Exception:
            pass

    def _recover_path_limit(self, target: RobotPose) -> bool:
        if (
            not set(self.alarms or ()) <= PATH_LIMIT_ALARMS
            or not target.differs_for_recovery(self._last_cmd)
            or not target.differs_for_recovery(self._recovery_target)
        ):
            return False
        actual = self.read_pose()
        if actual is None or not actual.in_follow_workspace():
            return False
        self.alarms = self._device.alarms()
        if not set(self.alarms) <= PATH_LIMIT_ALARMS:
            return False
        self._recovery_target = target
        self._device.clear_queue()
        self._pending_move = None
        if self.alarms:
            self._device.clear_alarms()
            self.alarms = self._device.alarms()
        return self.alarms == ()

    def follow_jester(self, target: RobotPose) -> bool:
        """Send the latest in-range target when the previous move has finished."""
        if not target.in_follow_workspace():
            self.follow_status = "Workspace limit"
            return False
        now = time.monotonic()
        if now - self._last_move_t < self._interval:
            return False

        self._last_move_t = now
        try:
            if self.alarms:
                codes = ", ".join(f"0x{alarm:02X}" for alarm in self.alarms)
                self.follow_status = f"Follower alarm {codes}"
                if not self._recover_path_limit(target):
                    return False
            if self._pending_move is not None:
                if self._device.current_queue_index() < self._pending_move:
                    self.follow_status = "Following"
                    return False
                self._pending_move = None
            if self._last_cmd is not None and target.cartesian() == self._last_cmd.cartesian():
                self.follow_status = "Following"
                return False
            self._queue_motion(target)
        except Exception as e:
            if self.follow_status != "Follower command failed":
                print(f"[{self.name}] follower command failed: {e}")
            self.follow_status = "Follower command failed"
            return False

        self._last_cmd = target
        self.follow_status = "Following"
        return True

    def _queue_motion(self, target: RobotPose) -> None:
        cartesian = target.cartesian()
        sequence = self.last_motion[2] + 1 if self.last_motion else 1
        self._pending_move = self._device.move_to(*cartesian, mode=PTPMode.MOVJ_XYZ)
        self.last_motion = cartesian, time.monotonic(), sequence

    def read_suction(self) -> bool:
        self._sucking = self._device.suction_on()
        return self._sucking

    def set_suck_immediate(self, enable: bool) -> None:
        self._device.suck_immediate(enable)
        self._sucking = enable

    def set_gripper(self, closed: bool) -> None:
        try:
            self._device.grip_immediate(closed)
        except Exception:
            self.gripper_closed = None
            raise
        self.gripper_closed = closed

    def set_suck(self, enable: bool) -> None:
        if enable == self._sucking:
            return
        try:
            self._device.suck(enable)
            self._sucking = enable
        except Exception as e:
            print(f"[{self.name}] suck error: {e}")

    @property
    def sucking(self) -> bool:
        return self._sucking

    def close(self) -> None:
        try:
            if self._sucking:
                self._device.suck(False)
        except Exception:
            pass
        try:
            self._device.close()
        except Exception:
            pass
