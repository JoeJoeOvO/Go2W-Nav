"""In-memory LowState tests. No ROS, network or robot."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import project_state as probe


def sample():
    imu = SimpleNamespace(quaternion=[1., 0., 0., 0.], gyroscope=[0.]*3,
                          accelerometer=[0., 0., 9.8])
    return SimpleNamespace(tick=1, motor_state=[SimpleNamespace(q=0., dq=0.) for _ in range(20)],
                           imu_state=imu)


class WindowTests(unittest.TestCase):
    def test_fields(self):
        msg = sample()
        self.assertTrue(probe.usable(msg))
        msg.motor_state[15].dq = math.nan
        self.assertFalse(probe.usable(msg))
        msg = sample()
        msg.imu_state.quaternion = [0.]*4
        self.assertFalse(probe.usable(msg))
        msg = sample()
        msg.motor_state = msg.motor_state[:15]
        self.assertFalse(probe.usable(msg))

    def test_windows(self):
        stats, msg = probe.Samples(), sample()
        with patch.object(probe.time, 'monotonic_ns', side_effect=[100+i*2_000_000 for i in range(3001)]):
            for i in range(3001):
                msg.tick = 2*i
                stats.take(msg)
        self.assertEqual(stats.bins, [10]*300)
        self.assertEqual(len(stats.times), 3000)
        self.assertEqual(stats.invalid, 0)

    def test_empty_and_bad(self):
        stats, msg = probe.Samples(), sample()
        with patch.object(probe.time, 'monotonic_ns', side_effect=[1, 20_000_001, 100_000_001]):
            stats.take(msg)
            msg.imu_state.gyroscope[0] = math.inf
            stats.take(msg)
            stats.take(sample())
        self.assertEqual(stats.invalid, 1)
        self.assertEqual(stats.bins[:6], [1, 0, 0, 0, 0, 1])

    def test_duplicate_and_reordered(self):
        stats = probe.Samples(5)
        with patch.object(probe.time, 'monotonic_ns', side_effect=[i*probe.STEP for i in range(5)]):
            for i, tick in enumerate((10, 10, 8, 10, 12)):
                msg = sample()
                msg.tick = tick
                stats.take(msg)
        self.assertEqual(stats.same_values, 1)
        self.assertEqual(stats.fresh, [1, 0, 0, 0, 1])
        self.assertEqual(stats.ages(), [20., 20.])

    def test_changed_fields_and_reset(self):
        stats = probe.Samples(5)
        with patch.object(probe.time, 'monotonic_ns', side_effect=[0, 1, 2, 3, 4]):
            for i, tick in enumerate((1000, 1000, 0, 2, 4)):
                msg = sample()
                msg.tick = tick
                msg.motor_state[0].q = i
                stats.take(msg)
        self.assertEqual(stats.changed_values, 1)
        self.assertEqual(stats.fresh, [1, 0, 0, 0, 0])
        self.assertEqual(stats.ages(), [20.])
