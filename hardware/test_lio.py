"""Synthetic pose alignment and rejection cases for the standalone Orin audit."""
import contextlib
import io
import unittest
from localization.audit import audit, angle, product, rotate


class AuditTest(unittest.TestCase):
    def test_pose_math(self):
        q=(.5**.5,0.,0.,.5**.5)
        self.assertAlmostEqual(rotate(q,[1,0,0])[1],1.)
        self.assertAlmostEqual(angle(q,tuple(-x for x in q)),0.)
        self.assertAlmostEqual(product(q,q)[3],1.)

    def test_reference(self):
        lines=[]
        rows=[]
        for i in range(10):
            stamp = 100000000*i
            lines.append(f'POSE {stamp} {stamp+1000} {i} 0 0 1 0 0 0')
            rows.append(dict(stamp_ns=stamp, x=1., y=5.+i, z=0., qw=.5**.5,qx=0,qy=0,qz=.5**.5))
        with contextlib.redirect_stdout(io.StringIO()) as report:
            self.assertEqual(audit(lines,rows),10)
            self.assertIn('0.00000/0.00000/0.00000',report.getvalue())
            with self.assertRaises(ValueError):
                audit(lines[::-1])
            with self.assertRaises(ValueError):
                audit(lines+['POSE 0 0 nan 0 0 1 0 0 0'])
            with self.assertRaises(ValueError):
                audit(lines+['POSE 1 1 0 0 0 0 0 0 0'])
