"""Passive Livox preview or project-only reception statistics. Sent to Python on the Orin over SSH stdin."""
import binascii
import select
import socket
import struct
import sys
import time
from collections import Counter
from contextlib import ExitStack

HOST = LIDAR = None
PORTS = (56301, 56401)
MAGIC = b'GO2W-LIVOX-2\n'


def classify(b, port):
    if len(b) < 36:
        return '包头不完整'
    if b[0] != 0:
        return '版本'
    if struct.unpack_from('<H', b, 1)[0] != len(b):
        return '长度'
    n = struct.unpack_from('<H', b, 5)[0]
    if port == PORTS[0]:
        if b[10] != 1:
            return '点云类型'
        if not 1 <= n <= 256 or len(b) != 36 + 14*n:
            return '点数或步长'
    elif port != PORTS[1] or b[10] != 0 or len(b) != 60:
        return 'IMU格式'
    crc = struct.unpack_from('<I', b, 24)[0]
    if crc == binascii.crc32(b[28:]):
        return 'verified'
    # Some devices leave the cloud CRC field empty. Only render standard
    # 96-point type-1 frames in this case. Never relax IMU integrity checks.
    if crc == 0 and port == PORTS[0] and n == 96:
        return 'preview'
    return 'CRC不符'


def bind_inputs(stack, host):
    streams = {}
    for port in PORTS:
        sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        # No SO_REUSEADDR or SO_REUSEPORT. An existing listener always wins.
        try:
            sock.bind((host, port))
        except OSError as exc:
            print('无法独占空闲端口 %d，停止接收。%s' % (port, exc), file=sys.stderr)
            return None
        streams[sock] = port
    return streams


def receive():
    with ExitStack() as stack:
        streams = bind_inputs(stack, HOST)
        if streams is None:
            return 2
        out = sys.stdout.buffer
        out.write(MAGIC)
        start = time.monotonic()
        next_tick = start + 0.1
        pc = imu = bad = preview = 0
        reasons = Counter()
        sample = bytearray()
        while True:
            ready = select.select(list(streams), [], [], .02)[0]
            for sock in ready:
                b, addr = sock.recvfrom(8192)
                if addr[0] != LIDAR:
                    continue
                port = streams[sock]
                kind = classify(b, port)
                if kind not in ('verified', 'preview'):
                    if not reasons and len(b) >= 36:
                        print('首个拒收包：端口 %d，版本 %d，实长 %d，声明长度 %d，点数 %d，类型 %d，CRC 是否为零 %s' %
                              (port,b[0],len(b),struct.unpack_from('<H',b,1)[0],
                               struct.unpack_from('<H',b,5)[0],b[10],b[24:28]==bytes(4)),file=sys.stderr)
                    reasons[kind] += 1
                    bad += 1
                    continue
                if port == PORTS[1]:
                    imu += 1
                else:
                    if kind == 'preview':
                        preview += 1
                    # Preview a subset only. Never forward raw IMU or save a capture.
                    if pc % 4 == 0 and len(sample) < 140000:
                        sample.extend(b[36:])
                    pc += 1
            now = time.monotonic()
            if now >= next_tick or now-start >= 20:
                out.write(struct.pack('<fIIIII', now-start, pc, imu, bad, preview, len(sample)) + sample)
                sample.clear()
                next_tick = now + .1
            if now-start >= 20:
                break
    if reasons:
        print('拒收统计：' + '，'.join('%s %d' % item for item in reasons.items()), file=sys.stderr)
    return 0 if pc else 3


class Reception:
    """Count accepted packets in host time. Inspect sensor stamps separately."""
    width = 100_000_000

    def __init__(self, windows):
        self.bins = [[0]*windows for _ in PORTS]
        self.stamps = [[], []]
        self.types = [set(), set()]
        self.rejected = Counter()
        self.preview = self.points = self.nonzero = 0

    def add(self, b, port, elapsed):
        kind = classify(b, port)
        if kind not in ('verified', 'preview'):
            self.rejected[kind] += 1
            return
        i = PORTS.index(port)
        self.bins[i][elapsed // self.width] += 1
        self.stamps[i].append(struct.unpack_from('<Q', b, 28)[0])
        self.types[i].add(b[11])
        if i == 0:
            import numpy as np
            self.preview += int(kind == 'preview')
            xyz = np.ndarray(((len(b)-36)//14, 3), dtype='<i4', buffer=b, offset=36,
                             strides=(14, 4))
            self.points += len(xyz)
            self.nonzero += int(np.count_nonzero(xyz.any(axis=1)))

    def report(self):
        import numpy as np
        seconds = len(self.bins[0]) * self.width / 1e9
        for i, label in enumerate(('点云', 'IMU')):
            bins = self.bins[i]
            stamps = self.stamps[i]
            print('%s %d 包，%.1f 包/秒，每 100ms 最少/中位/最多 %d/%.1f/%d 包，空窗 %d' %
                  (label, len(stamps), len(stamps)/seconds, min(bins), np.median(bins),
                   max(bins), bins.count(0)))
            if len(stamps) >= 2:
                diffs = np.array([(b-a)/1e6 for a,b in zip(stamps, stamps[1:])])
                med = np.median(diffs)
                print('  雷达时间类型 %s，时间不递增 %d，包间隔中位/最大 %.3f/%.3f ms' %
                      (sorted(self.types[i]), np.count_nonzero(diffs <= 0), med, diffs.max()))
                if med > 0 and len(self.types[i]) == 1:
                    print('  间隔超过中位数 1.5 倍 %d 次' % np.count_nonzero(diffs > 1.5*med))
        print('点云校验通过 %d 包，零校验字段仅预览 %d 包，非零点 %d/%d' %
              (len(self.stamps[0])-self.preview, self.preview, self.nonzero, self.points))
        print('拒收', sum(self.rejected.values()), dict(self.rejected))
        print('已释放端口。以上为接收统计，未保存原始数据。')
        return 0 if self.nonzero and self.stamps[1] else 3


def diagnose(host, lidar, windows=60):
    import numpy as np
    stats = Reception(windows)
    with ExitStack() as stack:
        streams = bind_inputs(stack, host)
        if streams is None:
            return 2
        for sock in streams:
            sock.setblocking(False)
        print('项目 NumPy', np.__version__, '正在被动接收 MID-360，约 %.1f 秒。' % (windows/10))
        duration = windows * stats.width
        start = time.monotonic_ns()
        while time.monotonic_ns() - start < duration:
            ready = select.select(list(streams), [], [], .01)[0]
            for sock in ready:
                try:
                    b, addr = sock.recvfrom(8192)
                except BlockingIOError:
                    continue
                elapsed = time.monotonic_ns() - start
                if elapsed < duration and addr[0] == lidar:
                    stats.add(b, streams[sock], elapsed)
    return stats.report()


if __name__ == '__main__':
    try:
        if len(sys.argv) == 4 and sys.argv[3] == '--stats':
            if sys.prefix != '/home/unitree/Go2W-Parkour/.venv':
                sys.exit('请使用项目环境。')
            sys.exit(diagnose(sys.argv[1], sys.argv[2]))
        if len(sys.argv) != 3:
            sys.exit('Use the desktop livox.sh launcher')
        HOST, LIDAR = sys.argv[1:]
        sys.exit(receive())
    except BrokenPipeError:
        sys.exit(0)
