"""Generate a stationary synthetic room, in the private replay packet format."""
import binascii
from pathlib import Path
import struct
import sys

START = 10_000_000_000


def packet(stamp, payload, imu):
    header = bytearray(36)
    struct.pack_into('<HHH', header, 1, len(payload)+36, 0 if imu else 4750, 1 if imu else 96)
    header[10] = 0 if imu else 1
    struct.pack_into('<Q', header, 28, stamp)
    struct.pack_into('<I', header, 24, binascii.crc32(header[28:]+payload))
    return header+payload


def room_point(i):
    # Three pairs of walls in millimetres, fixed sensor, no ground truth motion.
    a = ((i*173) % 1001)/500.-1
    b = ((i*307) % 1021)/510.-1
    axis = i%3
    v = [a,b,1 if (i//3)%2 else -1]
    v[axis], v[2] = v[2], v[axis]
    return struct.pack('<iiiBB', *(round(x*s) for x,s in zip(v,(3700,2650,1700))), 45, 16)


def generate(dest, seconds=6):
    with (dest/'points.raw').open('xb') as cloud, (dest/'imu.bin').open('xb') as imu:
        cloud.write(b'MID360RAW1\n')
        pattern = [b''.join(room_point(i*96+j) for j in range(96)) for i in range(625)]
        for i in range(seconds*10**9//480000+1):
            stamp=START+i*480000
            cloud.write(struct.pack('<QH',stamp,1380))
            cloud.write(packet(stamp,pattern[i%len(pattern)],False))
        for i in range(seconds*200+1):
            stamp=START+i*5000000
            imu.write(struct.pack('<Q',stamp))
            imu.write(packet(stamp,struct.pack('<6f',0,0,0,0,0,1),True))


if __name__=='__main__':
    generate(Path(sys.argv[1]))
