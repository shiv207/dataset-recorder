import unittest
import numpy as np
from axiom.residual import fit, propose


class ResidualTest(unittest.TestCase):
    def test_direction_and_bound(self):
        rows = []
        for seed, sign in enumerate([-1, 1]):
            rows.append(dict(seed=seed, success=sign > 0, attached=sign > 0,
                             min_suction_xy_error_m=0 if sign > 0 else None, rejected_actions=0,
                             residual=dict(exploration=True, noise=[sign, 0, 0], state=[1, 1, 1, 1])))
        policy = fit(rows)
        goal = [.28, .11, -.082]
        refined, record = propose(goal, 90, False, policy)
        self.assertGreater(refined[0], goal[0])
        self.assertLessEqual(max(np.abs(record["correction_mm"])), 1.5)
        self.assertEqual(refined[1:], goal[1:])
        self.assertEqual(propose(goal, 10, True, None), propose(goal, 10, True, None))
        with self.assertRaises(ValueError):
            fit([dict(row, residual=record) for row in rows])
