import itertools
import struct
import unittest
from unittest.mock import Mock, patch

from main import main, update_tracking
from pydobot.enums import PTPMode
from pydobot.message import Message
from robot import RobotController


class FakeDobot:
    def __init__(self, port, verbose, *, read_only, initialize_motion):
        self.sample = (200.0, 0.0, 50.0, 0.0, 0.0, 30.0, 40.0, 0.0)
        self.alarm_codes = ()
        self.moves = []
        self.completed = 0
        self.queue_clears = 0
        self.alarm_clears = 0

    def speed(self, **params):
        pass

    def pose(self):
        if self.sample is None:
            raise OSError("Serial response missing")
        return self.sample

    def alarms(self):
        return self.alarm_codes

    def current_queue_index(self):
        return self.completed

    def clear_queue(self):
        self.queue_clears += 1

    def clear_alarms(self):
        self.alarm_clears += 1
        self.alarm_codes = ()

    def move_to(self, x, y, z, r, *, mode):
        if mode != PTPMode.MOVJ_XYZ:
            raise ValueError("Simulated straight-line path exceeds joint travel")
        self.moves.append((x, y, z, r))
        return len(self.moves)


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("robot.Dobot", FakeDobot))
        self.enterContext(patch("robot.time.sleep"))
        self.enterContext(patch("robot.time.monotonic", side_effect=itertools.count()))
        self.leader = RobotController("leader")
        self.follower = RobotController("follower")
        self.leader_device = self.leader._device
        self.follower_device = self.follower._device

    def update(self):
        update_tracking(self.leader, self.follower)

    def test_holds_for_limit_and_resumes_with_first_reachable_pose(self):
        self.update()
        self.follower_device.completed = 1

        # Both axes pass the original clamp, but the combined reach does not.
        self.leader_device.sample = (300, 250, 50, 0, 40, 45, 40, 0)
        self.leader_device.alarm_codes = (0x42,)
        self.update()
        self.assertIn("Workspace limit", self.follower.follow_status)
        self.assertEqual(len(self.follower_device.moves), 1)

        self.leader_device.sample = (235, 30, 55, 5, 7, 35, 45, 0)
        self.update()
        self.assertEqual(self.follower_device.moves[-1], (235, 30, 55, 5))
        self.assertEqual(self.follower.follow_status, "Following")

    def test_does_not_queue_intermediate_targets_while_follower_moves(self):
        self.update()
        for x in (210, 220, 230):
            self.leader_device.sample = (x, 0, 50, 0, 0, 30, 40, 0)
            self.update()
        self.assertEqual(self.follower_device.moves, [(200, 0, 50, 0)])

        self.follower_device.completed = 1
        self.update()
        self.assertEqual(self.follower_device.moves[-1], (230, 0, 50, 0))

    def test_mirrors_submillimeter_motion_and_small_rotation(self):
        self.update()
        self.follower_device.completed = 1
        self.leader_device.sample = (200.25, 0.125, 50.25, 0.5, 0.5, 30, 40, 0.5)
        self.update()
        self.assertEqual(self.follower_device.moves[-1], (200.25, 0.125, 50.25, 0.5))

        self.follower_device.completed = 2
        self.update()
        self.assertEqual(len(self.follower_device.moves), 2)

    def test_stale_pose_and_follower_alarm_hold_while_telemetry_runs(self):
        self.leader_device.sample = None
        self.update()
        self.assertIn("Leader pose unavailable", self.follower.follow_status)

        self.leader_device.sample = (225, 0, 50, 0, 0, 30, 40, 0)
        self.follower_device.alarm_codes = (0x50,)
        self.update()
        self.assertIn("Follower alarm 0x50", self.follower.follow_status)
        self.assertEqual(self.follower_device.moves, [])
        self.assertEqual(self.follower_device.alarm_clears, 0)

        self.follower_device.alarm_codes = ()
        self.update()
        self.assertEqual(self.follower_device.moves, [(225, 0, 50, 0)])

    def test_recovers_trajectory_limit_after_a_different_reachable_target(self):
        self.update()
        self.follower_device.alarm_codes = (0x22,)
        self.update()
        self.assertEqual(self.follower_device.alarm_clears, 0)

        self.leader_device.sample = (225, 0, 50, 0, 0, -1, 40, 0)
        self.update()
        self.assertEqual(self.follower_device.alarm_clears, 0)

        self.leader_device.sample = (225, 0, 50, 0, 0, 33, 40, 0)
        self.follower_device.alarm_codes = (0x22, 0x50)
        self.update()
        self.assertEqual(self.follower_device.alarm_clears, 0)

        self.follower_device.alarm_codes = (0x22,)
        self.update()
        self.assertEqual(self.follower_device.alarm_clears, 1)
        self.assertEqual(self.follower_device.queue_clears, 1)
        self.assertEqual(self.follower_device.moves, [(200, 0, 50, 0), (225, 0, 50, 0)])


class ExternalLeaderTest(unittest.TestCase):
    def test_leader_reads_pose_and_alarms_without_writing_controls(self):
        pose = (200.0, 0.0, 50.0, 0.0, 0.0, 30.0, 40.0, 0.0)
        replies = []
        for command_id, params in ((10, struct.pack('<8f', *pose)), (20, bytes(16))):
            reply = Message()
            reply.id = command_id
            reply.params = params
            replies.append(reply.bytes())
        connection = Mock()
        connection.read_all.side_effect = (replies[0], replies[0], replies[0], replies[1])

        with patch("pydobot.dobot.serial.Serial", return_value=connection), patch("robot.time.sleep"):
            leader = RobotController("leader", read_only=True)
            self.assertEqual(leader.read_pose().x, pose[0])
            self.assertEqual(leader.poll_alarms(), ())

        with self.assertRaises(PermissionError):
            leader._device.move_to(210, 0, 50, 0)
        requests = [Message(call.args[0]) for call in connection.write.call_args_list]
        self.assertTrue({(msg.id, msg.ctrl) for msg in requests} == {(10, 0), (20, 0)})

    def test_single_recorder_selects_one_port_without_initializing_motion(self):
        with (
            patch("sys.argv", ["main.py", "--record"]),
            patch("main.find_dobot_ports", return_value=["usb-dobot"]),
            patch("main.RobotController") as controller,
            patch("main.run_recorder") as run,
        ):
            main()
        controller.assert_called_once_with("usb-dobot", name="Dobot", initialize_motion=False)
        self.assertIs(run.call_args.args[1], controller.return_value)
        controller.return_value.close.assert_called_once()

    def test_single_recorder_connection_preserves_motion_queue(self):
        pose = Message()
        pose.id = 10
        pose.params = struct.pack("<8f", 200, 0, 50, 0, 0, 30, 40, 0)
        suction = Message()
        suction.id, suction.ctrl = 62, 1
        connection = Mock()
        connection.read_all.side_effect = (pose.bytes(), pose.bytes(), suction.bytes())
        with patch("pydobot.dobot.serial.Serial", return_value=connection), patch("robot.time.sleep"):
            robot = RobotController("usb-dobot", initialize_motion=False)
            robot.set_suck_immediate(False)
        requests = [Message(call.args[0]) for call in connection.write.call_args_list]
        self.assertEqual([(msg.id, msg.ctrl) for msg in requests], [(10, 0), (10, 0), (62, 1)])

    def test_recorder_suction_bypasses_move_queue_and_requires_acknowledgement(self):
        from pydobot import Dobot

        reply = Message()
        reply.id, reply.ctrl = 62, 1
        device = Dobot.__new__(Dobot)
        with patch.object(device, "_send_command", return_value=Message(reply.bytes())) as send:
            device.suck_immediate(True)
            request = Message(send.call_args.args[0].bytes())
            self.assertEqual((request.id, request.ctrl, request.params), (62, 1, b"\x01\x01"))

            reply.ctrl = 3
            send.return_value = Message(reply.bytes())
            with self.assertRaises(ValueError):
                device.suck_immediate(False)
