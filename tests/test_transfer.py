from dataclasses import dataclass
import unittest
import numpy as np

from axiom.adaptation import ascent, choose, initial, update
from axiom.domains import PALETTES, camera_effects, sample, difficult_lighting, saturated
from axiom.transfer import compare, review


@dataclass
class Fixture:
    mass: float = .05
    friction: float = .4
    efficiency: float = .4
    light: float = 1000.
    camera_dx: float = 0.
    camera_dy: float = 0.
    camera_yaw: float = 0.
    distractors: tuple = ()


class TransferTest(unittest.TestCase):
    def test_exposure_trigger(self):
        image = np.full((10,10,3),75,dtype=np.uint8)
        image[0,:5,1]=255
        self.assertFalse(saturated(image))
        image[0,5,2]=252
        self.assertTrue(saturated(image))
        for i in range(100):
            _,settings=sample(Fixture(),i,"dim")
            self.assertTrue(.55 <= settings["exposure"] <= .84)

    def test_bounded_lift(self):
        rgb = np.zeros((32,32,3),dtype=np.uint8)
        args = (rgb,(.23,0.,-.09),(.23,-.14,.04,0.),initial())
        self.assertEqual(ascent(*args)["cap"],.022)
        choices = [ascent(*args, draw=i) for i in range(50)]
        self.assertEqual({d["cap"] for d in choices},{.022,.009,.007,.0055})
        self.assertEqual(choices[10],ascent(*args,draw=10))
        self.assertTrue(all(abs(x)<=2 for d in choices for x in d["state"]))

    def test_faint_marker_requires_contrast_and_pose(self):
        from axiom.calibration import marker_pixel, MARKERS, rectify
        rgb = np.full((256,256,3), 160, dtype=np.uint8)
        for marker, color in zip(MARKERS, [(180,160,180),(160,180,180)]):
            with self.assertRaises(ValueError):
                rectify(rgb, faint=True)
            x,y = map(round, marker_pixel(marker, rgb.shape))
            rgb[y-5:y+6,x-5:x+6] = color
        with self.assertRaises(ValueError):
            rectify(rgb)
        self.assertEqual(rectify(rgb, faint=True).shape, rgb.shape)

    def test_lighting_replay(self):
        _, env = sample(Fixture(), 23, "train")
        row = dict(environment=env, seed=23, success=False)
        pool = difficult_lighting([row, dict(row, success=True)])
        scene, actual = sample(Fixture(), 24, "train", pool)
        fresh, reference = sample(Fixture(), 24, "train")
        self.assertEqual(scene.light, env["ambient"])
        self.assertEqual(actual["lighting_source_seed"], 23)
        self.assertEqual(scene.mass, fresh.mass)
        self.assertEqual(actual["camera"], reference["camera"])
        with self.assertRaises(ValueError):
            sample(Fixture(), 24, "test", pool)
        with self.assertRaises(ValueError):
            difficult_lighting([dict(row, environment=dict(env, domain="validation"))])

    def test_paired_review(self):
        rows = [dict(seed=i//2, environment=None, instruction=str(i%2), success=True,
                     rejected_actions=0) for i in range(100)]
        base = dict(rollouts=rows)
        candidate = dict(rollouts=[dict(r, success=i>=5) for i,r in enumerate(rows)])
        result = compare(base, candidate)
        self.assertEqual((result["layouts"], result["lost"], result["gained"]), (50, 5, 0))
        self.assertFalse(review({"test":result})["passed_screen"])
        clean = compare(base, base)
        suites = dict(test=clean, original=clean, workshop=clean)
        self.assertTrue(review(suites)["passed_screen"])
        self.assertFalse(review(dict(suites, test=result))["passed_screen"])
        with self.assertRaises(ValueError):
            compare(base, dict(rollouts=rows[::-1]))

    def test_domains_repeat_and_hold_out(self):
        scene = Fixture(distractors=(Fixture(),))
        for domain in PALETTES:
            first = sample(scene, 1000, domain)
            self.assertEqual(first, sample(scene, 1000, domain))
            rgb = np.full((20,20,3), 120, dtype=np.uint8)
            np.testing.assert_array_equal(camera_effects(rgb, first[1], 1), camera_effects(rgb, first[1], 1))
        self.assertFalse(set(PALETTES["train"]) & set(PALETTES["test"]))

    def test_context_and_no_reuse(self):
        image = np.full((32,32,3), 50, dtype=np.uint8)
        base = initial()
        _, _, decision = choose(image, base)
        rows = [dict(seed=i, adaptation=dict(decision, action=i), environment={"domain": "train"},
                     success=i == 2, attached=i == 2, target_identified=True, rejected_actions=0)
                for i in range(4)]
        learned = update(base, rows)
        corrected, offset, choice = choose(image, learned)
        self.assertEqual(choice["action"], 2)
        self.assertEqual(offset, -.0018)
        self.assertGreater(corrected.mean(), image.mean())
        self.assertEqual(base["rounds"], 0)
        with self.assertRaises(ValueError):
            update(learned, rows)
        with self.assertRaises(ValueError):
            update(base, [dict(rows[0], environment={"domain": "test"})])
        self.assertEqual(choose(image, base, 55)[2], choose(image, base, 55)[2])
