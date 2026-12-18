"""Local regression tests. All records and test checkpoints live in RAM."""
import io
import math
import unittest

import numpy as np
import torch
from go2w_nav.perception.latency import VisionLatencyQueue, pose_delta
from go2w_nav.perception.sliding_window import SlidingWindowPointCloudGrid
from go2w_nav.planner.config import ARCHIVE_VERSION
from go2w_nav.planner.skill_interface.contracts import decode_command

from contract import NAMES, load_planner, packed, test_package as fixture
from offline import offline_skills, read_record, replay, synthetic, validate_record


def setUpModule():
    torch.set_num_threads(1)


class Offline(unittest.TestCase):
    def test_sequence(self):
        rows, trace = replay(synthetic())
        self.assertEqual(trace.shape, (80,33))
        self.assertEqual([d["skill"] for d in rows], [0]*4 + [1]*2 + [0]*8 + [1]*2)
        self.assertEqual([rows[k]["proprio"][0,54:57].argmax().item() for k in (1,7,11)], [0,1,2])
        for start in (20, 70):
            torch.testing.assert_close(trace[start:start+10,-1], .4 + .04*torch.arange(1,11))
        torch.testing.assert_close(rows[0]["goal"], torch.tensor([[2.,0.,-.45]]))
        for i, row in enumerate(rows):
            prev = trace[5*i-1,:16] if i else torch.zeros(16)
            torch.testing.assert_close(row["proprio"][0,34:50], prev, rtol=0, atol=0)
            self.assertEqual(row["delta"].abs().max(), 0)

    def test_hold_and_limits(self):
        s = offline_skills()
        g, c = torch.tensor([0]), torch.tensor([1])
        s.select(g, torch.ones(1,12))
        before = s.command.clone()
        for _ in range(5):
            s.after_step()
        with self.assertRaises(ValueError):
            s.select(c, torch.zeros(1,12))
        s.select(g, -torch.ones(1,12))
        torch.testing.assert_close(s.command[:,4:10], before[:,4:10])
        self.assertEqual(s.command[0,0], -2)
        for v, start in ((-2.,-1.), (2.,1.5), (.75,.75), (None,0.)):
            s.reset(torch.tensor([0]))
            if v is not None:
                cmd = torch.zeros(1,12)
                cmd[0,0], cmd[0,8] = v / 2, 1.
                s.select(g, cmd)
                for _ in range(20):
                    s.after_step()
            s.select(c, torch.full((1,12), 2.))
            self.assertEqual(s.vx_slew.item(), start)
            torch.testing.assert_close(s.command[0,:3], torch.tensor([1.5,0.,math.pi]))
        low = decode_command(1, -torch.ones(1,3))
        torch.testing.assert_close(low[0], torch.tensor([.5,0.,-math.pi]))

    def test_queue(self):
        queue = VisionLatencyQueue(1,(1,), "cpu", 2, 2, track_pose=True)
        ids = torch.tensor([0])
        q = torch.tensor([[1.,0.,0.,0.]])
        q90 = torch.tensor([[.5**.5,0.,0.,.5**.5]])
        a, b = torch.zeros(1,3), torch.tensor([[0.,1.,.1]])
        def push(t, pos, rot):
            queue.push(ids, torch.tensor([[t]], dtype=torch.uint8), torch.tensor([t]), pos_w=pos, quat_w=rot)
        push(0,a,q90)
        push(5,b,q)
        queue.flush(torch.tensor([6]))
        self.assertEqual(queue.occ.item(), 0)
        torch.testing.assert_close(pose_delta(b,q,queue), torch.tensor([[1.,0.,.1,-math.pi/2]]))
        queue.flush(torch.tensor([7]))
        self.assertEqual(queue.occ.item(), 5)
        self.assertEqual(pose_delta(b,q,queue).abs().max(), 0)
        push(10,a,q90)
        queue.reset()
        push(11,b,q)
        queue.flush(torch.tensor([12]))
        self.assertEqual(queue.occ.item(), 11)

    def test_unknown_and_history(self):
        r = synthetic(5)
        grid = SlidingWindowPointCloudGrid(1, "cpu")
        def occ(dist):
            return grid.update(r["scan_pos_w"], r["scan_quat_w"], dist)[0]
        unknown = torch.full_like(r["ranges"], torch.nan)
        first = occ(r["ranges"])
        self.assertGreater(first[0].sum(), 0)
        self.assertGreater(occ(unknown)[0].sum(), 0)
        grid.reset()
        self.assertEqual(occ(unknown).sum(), 0)
        clear = occ(torch.full_like(unknown, torch.inf))
        self.assertEqual(clear[0].sum(), 0)
        self.assertGreater(clear[1].sum(), 0)

    def test_record(self):
        r = synthetic(10)
        r["scan_ns"][1] -= 20_000_000
        r["scan_pos_w"][1] = r["pos_w"][4]
        r["scan_quat_w"][1] = r["quat_w"][4]
        def record(names):
            f = io.BytesIO()
            np.savez(f, schema="go2w-offline-1", names=names, **r)
            f.seek(0)
            return read_record(f)
        rows, _ = replay(record(NAMES))
        torch.testing.assert_close(rows[1]["delta"], torch.tensor([[.006,.000012,0.,.004]]), atol=1e-6, rtol=0)
        r["vx_com_b"] = torch.full((10,), -1.)
        self.assertNotIn("vx_com_b", record(NAMES))
        with self.assertRaisesRegex(ValueError,"order"):
            record(NAMES[::-1])

    def test_bad_records(self):
        for key, age in (("state_ns", 21), ("odom_ns", 41), ("scan_ns", 101)):
            with self.subTest(stale=key):
                r = synthetic(20)
                for clock in ("state_ns", "odom_ns", "t_ns", "scan_ns", "delivered_ns"):
                    r[clock] += 200_000_000
                r[key] -= age * 1_000_000
                with self.assertRaisesRegex(ValueError, key+" age"):
                    validate_record(r)
        for key, value in (("delivered_ns", 301_000_000),
                           ("estop", True), ("valid", False), ("q", torch.nan), ("quat_w",0.),
                           ("ranges", torch.nan), ("t_ns",0)):
            with self.subTest(key=key):
                r = synthetic(20)
                r[key][15 if len(r[key]) == 20 else 3] = value
                with self.assertRaises(ValueError):
                    validate_record(r)

    def test_swap(self):
        r = synthetic()
        a = packed(fixture(42))
        b = packed(fixture(43, mixed=True))
        def run(pkg):
            model, _ = load_planner(*pkg, test=True)
            return replay(r, model)[1]
        first, second, again = run(a), run(b), run(a)
        self.assertFalse(torch.equal(first[:,:16], second[:,:16]))
        torch.testing.assert_close(first, again, rtol=0, atol=0)

    def test_bad_packages(self):
        a = fixture(42)
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            load_planner(packed(a)[0], "0"*64)
        for change in (dict(version=ARCHIVE_VERSION), dict(skills=a["skills"][::-1]),
                       dict(enabled_skills=["climb","gait"]), dict(skill_dt=.01),
                       dict(mixed16=True,terrain_configs={}),
                       dict(config={**a["config"], "scan_delta":False}),
                       dict(config={k:v for k,v in a["config"].items() if k != "climb_vx_max"}),
                       dict(model={**a["model"], "skill_head.weight":torch.zeros(3,128)}),
                       dict(model={**a["model"], "skill_head.bias":torch.tensor([torch.nan,0.])})):
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                load_planner(*packed({**a, **change}), test=True)


if __name__ == "__main__":
    unittest.main()
