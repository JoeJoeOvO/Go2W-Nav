"""Synthetic Livox UDP frames. No contact with a device or display."""
import binascii
import struct
import unittest

import numpy as np
import cloud_view as view
import orin_receive as rx


def packet(imu=False, n=96, checksum=True):
    payload = bytes(24) if imu else struct.pack('<iiiBB', 1000, -2000, 500, 55, 0) * n
    b = bytearray(36) + payload
    struct.pack_into('<BHHH', b, 0, 0, len(b), 0, 1 if imu else n)
    b[10] = int(not imu)
    if checksum:
        struct.pack_into('<I', b, 24, binascii.crc32(b[28:]))
    return b


class LivoxTests(unittest.TestCase):
    def test_project_windows(self):
        r = rx.Reception(3)
        cloud = packet(checksum=False)
        cloud[36:50] = bytes(14)
        r.add(cloud, 56301, 0)
        r.add(packet(), 56301, r.width-1)
        r.add(packet(True), 56401, r.width)
        r.add(bytes(3), 56301, 2*r.width)
        self.assertEqual(r.bins, [[2, 0, 0], [0, 1, 0]])
        self.assertEqual((r.preview, r.points, r.nonzero), (1, 192, 191))
        self.assertEqual(sum(r.rejected.values()), 1)

    def test_integrity(self):
        for imu, port in ((True, 56401), (False, 56301)):
            b = packet(imu)
            self.assertEqual(rx.classify(b, port), 'verified')
            b[28] ^= 1
            self.assertEqual(rx.classify(b, port), 'CRC不符')
            self.assertEqual(rx.classify(b[:-1], port), '长度')

    def test_unverified_only_for_standard_cloud(self):
        b = packet(checksum=False)
        self.assertEqual(rx.classify(b, 56301), 'preview')
        self.assertEqual(rx.classify(b, 56401), 'IMU格式')
        self.assertEqual(rx.classify(packet(True, checksum=False), 56401), 'CRC不符')
        self.assertEqual(rx.classify(packet(n=95, checksum=False), 56301), 'CRC不符')
        b[0] = 1
        self.assertEqual(rx.classify(b, 56301), '版本')
        b[0], b[10] = 0, 2
        self.assertEqual(rx.classify(b, 56301), '点云类型')

    def test_stream(self):
        self.assertEqual(rx.MAGIC, view.MAGIC)
        cloud = packet(checksum=False)[36:]
        cloud[:14] = bytes(14)
        buf = bytearray(struct.pack('<fIIIII', 1., 10, 20, 3, 8, len(cloud))) + cloud[:-1]
        self.assertEqual(list(view.unpack(buf)), [])
        buf.append(cloud[-1])
        (elapsed, total, imu, rejected, preview, xyz), = view.unpack(buf)
        self.assertFalse(buf)
        self.assertEqual((elapsed, total, imu, rejected, preview), (1., 10, 20, 3, 8))
        self.assertEqual(len(xyz), 95)
        np.testing.assert_allclose(xyz[0], [1., -2., .5])
        self.assertEqual(view.draw(xyz, view.basis(.2, .3), 60.).size, (view.W, view.H))


if __name__ == '__main__':
    unittest.main()
