import unittest
import numpy as np
import torch
from axiom.target_chunks import features
from axiom.workspace import goal_from_image
from axiom.kinematics import CUP_DROP
from .model import WAM,geometry,unproject
from .data import H,Bank,manifest


class Checks(unittest.TestCase):
    def test_cartesian(self):
        g=torch.tensor([[.2,.1,-.4]])
        target=unproject(g)
        goal=goal_from_image(.2,.1,-.4)
        np.testing.assert_allclose(target[0],[goal[0],goal[1],goal[2]+CUP_DROP],atol=1e-6)
        x=torch.tensor([[.2,-.1,.04,0.]])
        prev=torch.zeros(1,5)
        actual=geometry(target,x,x,prev,torch.zeros(1),torch.tensor([13]))
        expected=features(goal,x[0].numpy(),False,prev[0].numpy(),x[0].numpy(),13)
        np.testing.assert_allclose(actual[0],expected,atol=1e-5)

    def test_causality(self):
        torch.manual_seed(1)
        model=WAM(16)
        args=(torch.randn(3,256),torch.randn(3,11),torch.rand(3,192))
        actions=torch.zeros(3,H,5)
        first=model.imagine(*args,actions)
        actions[:,4:,1]=.5
        second=model.imagine(*args,actions)
        for i in (0,2):
            torch.testing.assert_close(first[i][:,:4],second[i][:,:4])
            self.assertGreater((first[i][:,4:]-second[i][:,4:]).abs().max().item(),1e-5)

    def test_windows(self):
        rows,vocab,_=manifest()
        groups={}
        for e in rows:
            if not e["real"]:
                self.assertEqual(groups.setdefault(e["layout"],e["split"]),e["split"])
        bank=Bank(rows[:3]+[r for r in rows if r["real"]][:3],vocab,"cpu")
        for b in bank.batches(101):
            self.assertTrue(b["mask"][:,0].all())
            self.assertFalse((b["mask"][:,1:]&~b["mask"][:,:-1]).any())
            self.assertFalse((b["mask"]&~b["valid"][:,:-1]).any())
