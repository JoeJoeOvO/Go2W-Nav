"""Known 3-D offsets in a tilted frame. Synthetic logs only."""
import math
import unittest

import numpy as np

from localization.audit import product
from localization.loop_report import read_log


def fixture():
    # Rotate the world frame by -45 degrees about Y. Begin at +179°, finish at -179°.
    h = math.sqrt(.5)
    tilt = (math.cos(math.pi/8), 0, -math.sin(math.pi/8), 0)
    lines = ['UP %s 0 %s' % (-h, h)]
    for i in range(60):
        a = math.radians(179 if i < 30 else -179)
        q = np.array(product(tilt, (math.cos(a/2), 0, 0, math.sin(a/2))))
        pos = (0, 0, 0) if i < 30 else (h*(.3-.1), .4, h*(.3+.1))
        words = [i*10**8+1, i*10**8+2, *pos, *(q*(-1)**i)]
        lines.append('POSE ' + ' '.join(map(str, words)))
    return lines + ['RESULT loop_diagnostic frames 63 poses 60 packets 1 1 gaps 0 0 zero_crc_cloud 1']


class LoopTests(unittest.TestCase):
    def test_tilt_and_angle_wrap(self):
        track = read_log(fixture())
        xyz, delta, yaw, radii = track.compare([0, 2, 4, 6])
        self.assertAlmostEqual(np.linalg.norm(delta[:2]), .5)
        self.assertAlmostEqual(delta[2], .1)
        self.assertAlmostEqual(yaw, 2.)
        np.testing.assert_allclose(xyz[-1], delta)
        np.testing.assert_allclose(radii, [0, 0])

    def test_bad_window(self):
        for window in [[0, .5, 4, 6], [0, 2, 1, 3], [0, 2, 4, 9]]:
            with self.assertRaises(ValueError):
                read_log(fixture()).compare(window)

    def test_reject_incomplete_or_invalid(self):
        lines = fixture()
        for bad in [lines[1:], lines[:-1], lines[:3]+lines[4:],
                    [lines[0], lines[2], lines[1]]+lines[3:],
                    ['UP 0 0 0'] + lines[1:], lines[:-1]+['RESULT loop_diagnostic frames']]:
            with self.assertRaises(ValueError):
                read_log(bad)
