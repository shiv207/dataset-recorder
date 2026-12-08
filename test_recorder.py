import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec("cv2") is None:
    raise unittest.SkipTest("Install the recorder extra to run recorder tests")

import cv2
import numpy as np

from robot import RobotPose

from recorder.episodes import Dataset, Recorder
from recorder.jester import RobotFeed
from recorder.sources import Camera


class TestCameraCapture:
    def open(self, index):
        return True

    def read(self):
        time.sleep(1 / 30)
        return True, np.zeros((224, 224, 3), dtype=np.uint8)

    def release(self):
        pass


class TestFollower:
    last_motion = None
    gripper_closed = None

    def read_pose(self):
        return RobotPose(200, 0, 50, 0)

    def set_suck_immediate(self, enable):
        pass

    def set_gripper(self, closed):
        self.gripper_closed = closed


class RecorderTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.enterContext(patch("recorder.sources.cv2.VideoCapture", TestCameraCapture))
        self.camera = Camera(0, 224)
        self.robot = RobotFeed(TestFollower(), None)
        self.camera.start()
        self.addCleanup(self.camera.close)
        self.robot.start()
        self.addCleanup(self.robot.join)
        self.addCleanup(self.robot.stop)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("Recorder did not reach the expected state")
            time.sleep(0.01)

    def make_recorder(self, frame):
        recorder = Recorder(Dataset(self.path), 10, frame, lambda: self.robot.latest,
                            {"source": "hardware"})
        self.addCleanup(recorder.close)
        self.wait_for(recorder.available)
        return recorder

    def test_stale_camera_records_gap_then_recovers(self):
        frozen = None
        recorder = self.make_recorder(lambda: frozen or self.camera.latest)
        recorder.request("start", "Pick up the red block")
        self.wait_for(lambda: recorder.status.frames >= 2)
        frozen = self.camera.latest
        self.wait_for(lambda: "camera unavailable" in recorder.status.message)
        previous_count = recorder.status.frames
        frozen = None
        self.wait_for(lambda: recorder.status.frames > previous_count)
        recorder.request("label", True)
        recorder.request("stop")
        self.wait_for(lambda: recorder.status.saved == 1)

        saved = self.path / "episode_0001"
        metadata = json.loads((saved / "metadata.json").read_text())
        rows = [json.loads(line) for line in (saved / "data.jsonl").read_text().splitlines()]
        self.assertGreater(metadata["skipped_ticks"]["camera_unavailable"], 0)
        self.assertTrue(metadata["success"])
        self.assertEqual(metadata["frame_count"], len(rows))
        self.assertEqual(len(rows), len({row["camera_t_s"] for row in rows}))
        self.assertEqual(len(rows), len({row["robot_t_s"] for row in rows}))
        for index, row in enumerate(rows):
            self.assertEqual(row["frame_index"], index)
            self.assertIsNone(row["action"]["target_pose"])
            self.assertLessEqual(abs(row["camera_t_s"] - row["robot_t_s"]), 0.1)
            self.assertEqual(cv2.imread(str(saved / row["image"])).shape, (224, 224, 3))
        self.assertEqual(Dataset(self.path).summary(), (2, 1, 1, 1))

    def test_role_swap_saves_the_previous_follower_and_pauses_tracking(self):
        class Arm(TestFollower):
            def __init__(self, port, x):
                self.port = port
                self.x = x
                self.follow_status = "Following"

            def read_pose(self):
                return RobotPose(self.x, 0, 50, 0)

            def finish_pending_move(self):
                pass

            def promote_to_follower(self, *, external_leader):
                pass

            def demote_to_leader(self, *, external_leader):
                pass

            def read_suction(self):
                return False

        calls = []
        def track(leader, follower):
            calls.append((leader.port, follower.port))
            time.sleep(0.01)

        arm_a, arm_b = Arm("A", 200), Arm("B", 220)
        robot = RobotFeed(arm_b, track, leader=arm_a)
        robot.start()
        self.addCleanup(robot.join)
        self.addCleanup(robot.stop)
        recorder = Recorder(Dataset(self.path), 10, None,
                            lambda: None if robot.swap_pending.is_set() else robot.latest, {})
        self.addCleanup(recorder.close)

        self.wait_for(recorder.available)
        recorder.request("start", "First follower")
        self.wait_for(lambda: recorder.status.active and recorder.status.frames >= 2)
        robot.request_swap(recorder.save_before_swap)
        self.wait_for(lambda: not robot.swap_pending.is_set())
        self.assertEqual(recorder.status.saved, 1)
        self.assertTrue(robot.tracking_paused.is_set())
        self.assertIs(robot.follower, arm_a)
        self.assertNotIn(("B", "A"), calls)

        robot.tracking_paused.clear()
        self.wait_for(lambda: ("B", "A") in calls and recorder.available())
        recorder.request("start", "Second follower")
        self.wait_for(lambda: recorder.status.active and recorder.status.frames >= 2)
        recorder.request("stop")
        self.wait_for(lambda: recorder.status.saved == 2)
        for episode, x in [(1, 220), (2, 200)]:
            path = self.path / f"episode_{episode:04d}" / "data.jsonl"
            self.assertEqual({json.loads(line)["state"]["end_effector_pose"][0]
                              for line in path.read_text().splitlines()}, {x})

    def test_write_failure_leaves_partial_and_can_retry(self):
        recorder = self.make_recorder(lambda: self.camera.latest)
        with patch("recorder.episodes.Path.write_bytes", side_effect=OSError("Disk full")):
            with self.assertLogs("recorder.episodes", level="ERROR"):
                recorder.request("start", "Failed take")
                self.wait_for(lambda: recorder.status.message.startswith("Recording error"))
        self.assertEqual(list(self.path.glob("episode_*")), [])
        self.assertEqual(len(list(self.path.glob(".partial-episode-*"))), 1)

        recorder.request("start", "Retry")
        self.wait_for(lambda: recorder.status.frames >= 1)
        recorder.request("stop")
        self.wait_for(lambda: recorder.status.saved == 1)
        self.assertEqual(Dataset(self.path).summary(), (2, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()
