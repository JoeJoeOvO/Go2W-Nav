"""Synthetic data only, including windows with valid packets but no fresh state."""
import unittest

from project_inputs import PORTS, Radar, Samples, STRIDE, coverage
from test_livox import packet


class JointTests(unittest.TestCase):
    def test_joint_windows(self):
        radar = Radar(4)
        states = Samples(4*STRIDE)
        states.fresh[:] = [10]*len(states.fresh)
        states.fresh[STRIDE+2] = 0
        for i in range(4):
            radar.add(packet(checksum=i==1), PORTS[0], i*radar.width)
            if i != 2:
                radar.add(packet(imu=True), PORTS[1], (i+1)*radar.width-1)
        self.assertEqual(coverage(radar, states), (2, [2, 3]))
        self.assertEqual(radar.verified_bins, [0, 1, 0, 0])
        self.assertEqual(radar.preview, 3)

    def test_gate_and_rejections(self):
        radar = Radar(1)
        radar.add(packet(), PORTS[0], -1)
        radar.add(packet(), PORTS[0], radar.width)
        zeros = packet(checksum=False)
        zeros[36:] = bytes(len(zeros)-36)
        radar.add(zeros, PORTS[0], 0)
        bad = packet()
        bad[-1] ^= 1
        radar.add(bad, PORTS[0], 0)
        radar.add(packet(imu=True), PORTS[1], 0)
        states = Samples(STRIDE)
        states.fresh[:] = [1]*STRIDE
        self.assertEqual(coverage(radar, states), (0, [1]))
        self.assertEqual(radar.bins, [[1], [1]])
        self.assertEqual(radar.verified_bins, [0])
        self.assertEqual(sum(radar.rejected.values()), 1)

    def test_tilt_sign_and_body_pitch(self):
        import numpy as np
        from project_inputs import compare
        def vector(deg):
            t = np.radians(deg)
            return np.array([np.sin(t), 0., np.cos(t)])
        np.testing.assert_allclose(compare(9.4*vector(6), vector(-39)), [45, 0], atol=2e-6)
        np.testing.assert_allclose(compare(vector(0), vector(45)), [-45, 90], atol=2e-6)
        with self.assertRaises(ValueError):
            compare(vector(0), np.zeros(3))

    def test_crc_and_imu_fields(self):
        import binascii
        import struct
        radar = Radar(2)
        b = packet(imu=True)
        struct.pack_into('<6f', b, 36, 1, 2, 3, -0.5, 0, 1)
        radar.add(b, PORTS[1], 1)
        self.assertEqual(radar.imu, [])
        struct.pack_into('<I', b, 24, binascii.crc32(b[28:]))
        radar.add(b, PORTS[1], radar.width)
        self.assertEqual(radar.imu, [(1, 1., 2., 3., -.5, 0., 1.)])

    def test_body_duplicate_excluded(self):
        from project_inputs import Body
        from test_project_state import sample
        from unittest.mock import patch
        msg = sample()
        states = Body(10)
        with patch('project_state.time.monotonic_ns', side_effect=[0, 1, 100000000]):
            states.take(msg)
            msg.imu_state.accelerometer[2] = 9.
            states.take(msg)
            msg.tick += 2
            states.take(msg)
        self.assertEqual([(r[0],r[6]) for r in states.imu], [(0,9.8),(1,9.)])
