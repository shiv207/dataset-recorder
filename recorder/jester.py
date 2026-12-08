"""Run JESTER's existing tracking loop and publish follower observations."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import Future
from threading import Event, Thread

from robot import RobotController

from .sources import MotionCommand, RobotSample

LOG = logging.getLogger(__name__)


class RobotFeed:
    def __init__(
        self, follower: RobotController, track: Callable[[RobotController, RobotController], object] | None,
        *, leader: RobotController | None = None, external_leader: bool = False,
    ) -> None:
        self.follower = follower
        self.track = track
        self.leader = leader
        self.external_leader = external_leader
        self.tracking_paused = Event()
        self.swap_pending = Event()
        self.swap_error: str | None = None
        self._swap_saved: Future[None] | None = None
        self._tool_times: dict[str, float | None] = {}
        self.latest: RobotSample | None = None
        self.status = "Waiting for follower"
        self.suction_on: bool | None = None
        self.suction_error: str | None = None
        self.toggle_pending = Event()
        self._suction_at: float | None = None
        self._stop = Event()
        self._worker = Thread(target=self._run, name="jester-robot")

    def start(self) -> None:
        self._worker.start()

    def toggle_suction(self) -> None:
        self.toggle_pending.set()

    def request_swap(self, save: Callable[[], Future[None]]) -> None:
        if self.leader is None or self.swap_pending.is_set():
            return
        self.swap_error = None
        self.swap_pending.set()
        self.tracking_paused.set()
        self._swap_saved = save()

    def _swap_roles(self) -> None:
        # Requests made before the swap belonged to the previous follower.
        self.toggle_pending.clear()
        try:
            self._swap_saved.result()
            self.follower.finish_pending_move()
            self.leader.promote_to_follower(external_leader=self.external_leader)
            self.follower.demote_to_leader(external_leader=self.external_leader)
            self._tool_times[self.follower.port] = self._suction_at
            self.leader, self.follower = self.follower, self.leader
            self.latest = None
            self.suction_on = None
            self._suction_at = None
            try:
                self.suction_on = self.follower.read_suction()
                self._suction_at = self._tool_times.get(self.follower.port)
                if self.suction_on and self._suction_at is None:
                    self._suction_at = time.monotonic()
                self.suction_error = None
            except Exception as exc:
                self.suction_error = f"Cannot read suction. Use Turn suction off to reset it. ({exc})"
        except Exception as exc:
            self.swap_error = f"Could not swap roles: {exc}"
            LOG.exception("Could not swap robot roles")
        finally:
            self._swap_saved = None
            self.swap_pending.clear()

    def stop(self) -> None:
        self._stop.set()

    def join(self) -> None:
        self._worker.join()

    def _set_suction(self, enable: bool) -> None:
        try:
            self.follower.set_suck_immediate(enable)
        except Exception as exc:
            self.suction_on = None
            self.latest = None
            self.suction_error = f"Suction command failed: {exc}"
            LOG.warning("%s", self.suction_error)
        else:
            self.suction_on = enable
            self._suction_at = time.monotonic()
            self.suction_error = None

    def _run(self) -> None:
        self._set_suction(False)
        read_at = 0.0
        try:
            while not self._stop.is_set():
                if self.swap_pending.is_set():
                    if self._swap_saved is not None and self._swap_saved.done():
                        self._swap_roles()
                    self._stop.wait(0.01)
                    continue
                if self.toggle_pending.is_set():
                    # For unknown state, an acknowledged OFF restores a baseline.
                    self._set_suction(self.suction_on is False)
                    self.toggle_pending.clear()
                if self._stop.is_set():
                    break
                if time.monotonic() >= read_at:
                    read_at = time.monotonic() + 1 / 18
                    self._publish_sample()
                if self._stop.is_set():
                    break
                if self.toggle_pending.is_set():
                    continue
                if self.track is not None and not self.tracking_paused.is_set():
                    self.track(self.leader, self.follower)
                    self._update_status(self.follower.follow_status if self.latest else "Follower pose unavailable")
                else:
                    if self.track is not None:
                        self._update_status("Tracking paused")
                    self._stop.wait(0.01)
        except Exception:
            self.latest = None
            self._update_status("Robot worker stopped. Check the terminal.")
            LOG.exception("Robot worker stopped")
        finally:
            if self.suction_on is not False:
                self._set_suction(False)

    def _update_status(self, message: str) -> None:
        if message != self.status:
            LOG.info("Robot: %s", message)
            self.status = message

    def _publish_sample(self) -> None:
        measured = self.follower.read_pose()
        now = time.monotonic()
        if measured is None or not all(map(math.isfinite, (*measured.cartesian(), *measured.joints()))):
            self.latest = None
            self._update_status("Follower pose unavailable")
            return
        if self.track is None:
            self._update_status("Dobot connected")
        pose, joints = measured.cartesian(), measured.joints()
        sent = self.follower.last_motion
        motion = MotionCommand(*sent) if sent is not None else None

        self.latest = RobotSample(
            now, pose, joints, self.suction_on, self._suction_at if self.suction_on else None,
            self._suction_at, motion, self.follower.gripper_closed,
        )
