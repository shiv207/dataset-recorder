import math
from pathlib import Path
import random
import tempfile
import unittest
from xml.etree import ElementTree

import torch
from torch.nn import functional as F

from axiom.calibration import similarity
from axiom.data import limit_cartesian_step, physical_pose, real_row, relative_action
from axiom.dobot_asset import write_urdf
from axiom.kinematics import JOINT_LIMITS, fk, hardware_joints, ik, sim_joints
from axiom.model import WaveMixer, linear_wave
from axiom.safety import Box, Interlocks, Limits, validate
from axiom.workspace import goal_from_image, goal_training_label


class KinematicsTest(unittest.TestCase):
    def test_round_trip_and_joint_convention(self):
        rng = random.Random(14)
        for _ in range(300):
            q = tuple(rng.uniform(*bounds) for bounds in JOINT_LIMITS)
            with self.subTest(q=q):
                for actual, expected in zip(hardware_joints(sim_joints(q)), q):
                    self.assertAlmostEqual(actual, expected)
                pose = fk(q)
                solution = ik(pose, reference=q)
                self.assertLess(math.dist(fk(solution), pose), 1e-9)

    def test_unreachable_and_singular(self):
        for pose in ((.9, 0, 0, 0), (0, 0, 0, 0), (.23, 0, 0, math.nan)):
            with self.assertRaises(ValueError):
                ik(pose)

    def test_linkage_has_exactly_four_driven_joints(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "robot.urdf"
            write_urdf(path)
            joints = ElementTree.parse(path).getroot().findall("joint")
        self.assertEqual({j.get("name") for j in joints if j.find("mimic") is None},
                         {"j1", "j2", "j3_relative", "j4"})
        self.assertEqual({j.find("mimic").get("joint") for j in joints if j.find("mimic") is not None},
                         {"j2", "j3_relative"})


class DatasetTest(unittest.TestCase):
    def test_relative_action_and_yaw_wrap(self):
        observed = physical_pose((220, -40, 15, 179))
        target = physical_pose((230, -40, 12, -179))
        dx, dy, dz, yaw, suction = relative_action(observed, target, True)
        for actual, expected in zip((dx, dy, dz, yaw, suction), (.010, 0., -.003, math.radians(2), True)):
            self.assertAlmostEqual(actual, expected)

    def test_physical_missing_labels_stay_missing(self):
        row = {"state": {"end_effector_pose": [205, 0, 20, 0], "joint_angles": None, "suction_on": False},
               "action": {"target_pose": None, "suction_on": False},
               "frame_index": 0, "t_s": 0.1, "instruction": "Pick up the red block", "image": None}
        converted = real_row(row, "episode", 1, "pickup")
        self.assertTrue(converted["terminal"])
        self.assertIsNone(converted["contact"])
        self.assertIsNone(converted["attached"])
        self.assertEqual(converted["action"], [None, None, None, None, False])

    def test_recorder_acknowledgement_is_aligned_to_the_observation(self):
        observed = {"state": {"end_effector_pose": [205, 0, 20, 0], "joint_angles": None, "suction_on": False},
                    "action": {"target_pose": [205, 0, 20, 0], "suction_on": False},
                    "frame_index": 0, "t_s": .1, "instruction": "Pick up the red block", "image": None}
        follow = {"t_s": .2, "action": {"target_pose": [208, 0, 20, 0], "suction_on": True,
                                        "motion_t_s": .15, "suction_t_s": .17}}
        aligned = real_row(observed, "episode", 2, "pickup", follow)
        self.assertFalse(aligned["suction"])
        self.assertTrue(aligned["action"][4])
        self.assertAlmostEqual(aligned["action"][0], .003)
        across_gap = real_row(observed, "episode", 2, "pickup", {**follow, "t_s": .4})
        self.assertFalse(across_gap["action"][4])

    def test_legacy_step_limit_retains_translation_direction_and_tool_command(self):
        action = limit_cartesian_step([.03, -.04, 0., .8, True], (.01, .02))
        for actual, expected in zip(action, (.006, -.008, 0., .02, True)):
            self.assertAlmostEqual(actual, expected)


class WaveTest(unittest.TestCase):
    def test_fft_matches_direct_convolution_with_asymmetric_kernel(self):
        generator = torch.Generator().manual_seed(328)
        field = torch.randn(2, 6, 7, 9, generator=generator)
        filters = torch.randn(3, 5, 3, generator=generator)
        weights = filters.flip((1, 2)).repeat_interleave(2, dim=0)[:, None, :, :]
        direct = F.conv2d(field, weights, padding=(2, 1), groups=6)
        torch.testing.assert_close(linear_wave(field, filters), direct, atol=3e-6, rtol=1e-5)

    def test_no_opposite_edge_wrap_and_gradients(self):
        field = torch.zeros(1, 4, 8, 10)
        field[:, :, 0, 0] = 1
        channel = WaveMixer(2, 2)
        output = channel(field)
        self.assertLess(output[:, :, -2:, -2:].abs().max().item(), 1e-6)
        output.square().sum().backward()
        for parameter in (channel.frequency, channel.damping, channel.phase):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)


class WorkspaceTest(unittest.TestCase):
    def test_camera_projection_round_trip(self):
        spec = {"x": .259, "y": -.061, "size": .041}
        recovered = goal_from_image(*goal_training_label(spec))
        self.assertAlmostEqual(recovered[0], spec["x"])
        self.assertAlmostEqual(recovered[1], spec["y"])
        self.assertAlmostEqual(recovered[2], -.130 + spec["size"])

    def test_camera_calibration_removes_mount_translation_and_yaw(self):
        target = ((220, 60), (220, 180))
        angle = .04
        mount = complex(math.cos(angle), math.sin(angle))
        raw = [mount * complex(*xy) + complex(4, -3) for xy in target]
        transform = similarity([(p.real, p.imag) for p in raw], target)
        probe = mount * complex(175, 125) + complex(4, -3)
        mapped = transform @ [probe.real, probe.imag, 1.]
        self.assertAlmostEqual(mapped[0], 175.)
        self.assertAlmostEqual(mapped[1], 125.)

    def test_motion_guard_checks_interlocks_and_speed(self):
        limits = Limits(Box((.12, -.2, -.04), (.31, .2, .13)), -.13, .06, .008, .004,
                        .12, 1., 1., 5., .12, .02, .8, ())
        start = (.23, .02, .05, 0.)
        q = ik(start)
        causal = Interlocks(True, True, False, .01)
        options = {"suction_now": False, "suction_next": False, "feasibility": .95}
        target, _ = validate(limits, causal, start, q, (.004, 0, 0, 0), (0.,)*4, .1, **options)
        self.assertAlmostEqual(target[0], .234)
        with self.assertRaisesRegex(ValueError, "Velocity"):
            validate(limits, causal, start, q, (.02, 0, 0, 0), (0.,)*4, .1, **options)
        with self.assertRaisesRegex(ValueError, "Interlock"):
            validate(limits, Interlocks(True, True, False, .13), start, q,
                     (.004, 0, 0, 0), (0.,)*4, .1, **options)


if __name__ == "__main__":
    unittest.main()
