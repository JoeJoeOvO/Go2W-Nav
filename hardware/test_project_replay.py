"""Replay math and validation on synthetic data, without any robot access."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from go2w_nav.perception.latency import pose_delta
from project_replay import parse, pose_changes, previous_ages


class ReplayTests(unittest.TestCase):
    def test_against_planner(self):
        rng = np.random.default_rng(48)
        pos = rng.normal(size=(128,3))*3
        quat = rng.normal(size=(128,4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        p, q = torch.from_numpy(pos), torch.from_numpy(quat)
        ref = SimpleNamespace(scan_pos_w=p[:-1],scan_quat_w=q[:-1])
        np.testing.assert_allclose(pose_changes(pos,quat),pose_delta(p[1:],q[1:],ref).numpy(),
                                   atol=1e-12, rtol=0)

    def test_previous_only(self):
        ns = np.array([0,100,201])*1_000_000+1058154124160
        np.testing.assert_array_equal(previous_ages(ns), [0,20,40,60,80,0,20,40,60,80,100])

    def test_reject(self):
        a = dict(stamp_ns=10,mono_in_ns=100,mono_done_ns=120,x=0,y=0,z=0,
                 qw=1,qx=0,qy=0,qz=0,resets=0)
        b = dict(a,stamp_ns=20,mono_in_ns=200,mono_done_ns=220)
        parse([a,b])
        for change in [dict(x='nan'),dict(qw=0),dict(stamp_ns=10),dict(resets=1),
                       dict(mono_in_ns=230),dict(mono_done_ns=119)]:
            with self.assertRaises(ValueError):
                parse([a,dict(b,**change)])
