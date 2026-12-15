from pathlib import Path
import unittest

import torch

from axiom.data import Episode, paired_layouts
from axiom.model import AXIOM, ModelConfig
from axiom.target_chunks import features, decoder, objective


class PairedTest(unittest.TestCase):
    def test_dwell_time_and_padding(self):
        pose = [.22, .04, -.03, 0.]
        inputs = [features([.22, .04, -.09], pose, False, [0]*3, pose, t) for t in (10, 14)]
        self.assertNotEqual(inputs[0][-1], inputs[1][-1])
        state = torch.stack([torch.from_numpy(x) for x in inputs])
        actions = torch.zeros(2, 8, 5)
        valid = torch.zeros(2, 8, dtype=torch.bool)
        valid[:, 0] = True
        model = decoder()
        loss = objective(model, (state, actions, valid))
        actions[:, 1:, :] = 1
        torch.testing.assert_close(loss, objective(model, (state, actions, valid)))

    def test_pair_integrity(self):
        def episode(color, other):
            scene = dict(color=color, distractors=[dict(color=other)])
            meta = dict(scene=scene, layout_seed=0, selector="paired")
            row = dict(instruction=f"Pick up the {color} block", pose=[0.] * 4)
            return Episode(Path("."), meta, [row], "train", "")

        a, b = episode("red", "blue"), episode("blue", "red")
        self.assertEqual(len(paired_layouts([a, b])), 1)
        for invalid in ([a], [a, a]):
            with self.assertRaises(ValueError):
                paired_layouts(invalid)
        b.split = "test"
        with self.assertRaises(ValueError):
            paired_layouts([a, b])
        b.split = "train"
        b.rows[0]["instruction"] = a.rows[0]["instruction"]
        with self.assertRaises(ValueError):
            paired_layouts([a, b])

    def test_action_gradients_reach_grounding(self):
        config = ModelConfig(vocab_size=9, resolution=64, field=8, width=32,
                             groups=4, depth=1, radius=2, goal_head=True, grounding=True)
        model = AXIOM(config)
        image = torch.randint(256, (1, 3, 64, 64)).expand(2, -1, -1, -1)
        motion = model(image, torch.tensor([[2, 3], [2, 4]]), torch.zeros(2, 16),
                       torch.zeros(2, dtype=torch.long))[0]
        self.assertEqual(motion.shape, (2, 8, 4))
        motion.square().mean().backward()
        self.assertGreater(model.grounding.query.weight.grad.norm().item(), 0)
