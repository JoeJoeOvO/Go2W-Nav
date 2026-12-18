"""Read-only concurrent reception. Only host arrival times share a time base."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import os
import select
import site
import struct
import sys
import time

import numpy as np
from orin_receive import PORTS, Reception, bind_inputs
from project_state import STEP, Samples

WINDOWS = 60
STRIDE = Reception.width // STEP


class Body(Samples):
    def __init__(self, steps):
        super().__init__(steps)
        self.imu = []

    def take(self, msg):
        before = len(self.accepted)
        super().take(msg)
        if len(self.accepted) > before:
            imu = msg.imu_state
            self.imu.append(((self.accepted[-1]-self.start)//Reception.width,
                             *imu.gyroscope, *imu.accelerometer))


def direction(a):
    length = np.linalg.norm(a)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('加速度方向不确定')
    return a/length


def compare(body, lidar):
    # Hypothesis only: the IMU axes follow B and L, and L to B is a pure Y rotation.
    b, l = direction(body), direction(lidar)
    if min(np.hypot(b[0], b[2]), np.hypot(l[0], l[2])) < 0.1:
        raise ValueError('XZ 投影太小')
    angle = np.arctan2(b[0]*l[2]-b[2]*l[0], b[0]*l[0]+b[2]*l[2])
    rotated = np.array([(l[0]+l[2])/np.sqrt(2), l[1], (l[2]-l[0])/np.sqrt(2)])
    residual = np.arccos(np.clip(b @ rotated, -1., 1.))
    return np.degrees(angle), np.degrees(residual)


def report_tilt(body, lidar):
    print('=== 静止时的双 IMU 方向检查 ===')
    averages = []
    for label, rows in [('机身（原值）', body), ('雷达（g）', lidar)]:
        if not rows:
            print(label, '无合格样本，跳过方向检查。')
            return
        data = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(data).all():
            print(label, '含非有限数，跳过方向检查。')
            return
        gyro = np.linalg.norm(data[:,1:4], axis=1)
        acc = data[:,4:]
        avg = acc.mean(axis=0)
        print('%s %d 条，加速度均值 [%.4f %.4f %.4f]，模长 %.4f，角速度模长 P95 %.4f' %
              (label, len(rows), *avg, np.linalg.norm(avg), np.percentile(gyro, 95)))
        averages.append({i: acc[data[:,0] == i].mean(axis=0) for i in np.unique(data[:,0])})
    b, l = averages
    both = sorted(b.keys() & l.keys())
    if not both:
        print('两路没有共同窗口，跳过方向检查。')
        return
    try:
        values = np.array([compare(b[i], l[i]) for i in both])
    except ValueError as exc:
        print(exc, '跳过方向检查。')
        return
    lo, middle, hi = np.percentile(values[:,0], [5,50,95])
    print('共同窗口 %d，假设仅绕 Y 轴，雷达到机身角度 P5/中位/P95 %.2f/%.2f/%.2f 度' %
          (len(both), lo, middle, hi))
    print('按仿真 +45 度旋转后，两路加速度方向夹角中位/P95 %.2f/%.2f 度' %
          tuple(np.percentile(values[:,1], [50,95])))
    print('仅供静止排查，未标定外参或写入参数。')


class Radar(Reception):
    def __init__(self, windows):
        super().__init__(windows)
        self.imu = []
        self.nonempty = [False] * windows
        self.verified_bins = [0] * windows

    def add(self, b, port, elapsed):
        if not 0 <= elapsed < self.width * len(self.nonempty):
            return
        imu_count = len(self.stamps[1])
        before = self.nonzero
        verified = len(self.stamps[0]) - self.preview
        super().add(b, port, elapsed)
        i = elapsed // self.width
        # Only the CRC-verified IMU branch of Reception increments this counter.
        if len(self.stamps[1]) > imu_count:
            self.imu.append((i, *struct.unpack_from('<6f', b, 36)))
        if self.nonzero > before:
            self.nonempty[i] = True
        self.verified_bins[i] += len(self.stamps[0]) - self.preview - verified


def collect(streams, lidar, start, radar):
    end = start + radar.width * len(radar.nonempty)
    while time.monotonic_ns() < end:
        ready = select.select(list(streams), [], [], .01)[0]
        for sock in ready:
            try:
                b, addr = sock.recvfrom(8192)
            except BlockingIOError:
                continue
            now = time.monotonic_ns()
            if addr[0] == lidar:
                radar.add(b, streams[sock], now-start)


def coverage(radar, states):
    n = len(radar.nonempty)
    if len(states.fresh) != n*STRIDE:
        raise ValueError('窗口数不匹配')
    missed = []
    for i in range(n):
        if not (radar.nonempty[i] and radar.bins[1][i] and
                all(states.fresh[i*STRIDE:(i+1)*STRIDE])):
            missed.append(i+1)
    return n-len(missed), missed


def measure(host, lidar, spin, states):
    radar = Radar(len(states.fresh)//STRIDE)
    with ExitStack() as stack:
        streams = bind_inputs(stack, host)
        if streams is None:
            return 2
        for sock in streams:
            sock.setblocking(False)
        states.start = time.monotonic_ns()+200_000_000
        end = states.start + STEP*len(states.fresh)
        with ThreadPoolExecutor(max_workers=1) as pool:
            reader = pool.submit(collect, streams, lidar, states.start, radar)
            while time.monotonic_ns() < end:
                spin()
                if reader.done():
                    reader.result()
            reader.result()
    states.report()
    radar.report()
    count, missed = coverage(radar, states)
    print('100 ms 联合覆盖（含预览点云）%d/%d，缺失窗序号（前 10 个）%s' %
          (count, len(radar.nonempty), missed[:10]))
    print('含至少一包校验通过点云的窗口 %d/%d' %
          (sum(bool(n) for n in radar.verified_bins), len(radar.nonempty)))
    print('仅比较 Orin 收到数据的时间，未做传感器时钟同步或定位。')
    report_tilt(states.imu, radar.imu)
    return 0 if not missed else 3


def main(host, lidar):
    root = Path('/home/unitree/Go2W-Parkour/.venv')
    if (Path(sys.prefix) != root or sys.prefix == sys.base_prefix or site.ENABLE_USER_SITE
            or root not in Path(np.__file__).resolve().parents):
        sys.exit('项目 Python 或 NumPy 来源不符，停止。')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from unitree_go.msg import LowState

    states = Body(WINDOWS*STRIDE)
    seen = False

    def callback(msg):
        nonlocal seen
        seen = True
        if states.start is not None and time.monotonic_ns() >= states.start:
            states.take(msg)

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node('go2w_input_probe_%d' % os.getpid(),
                                 enable_rosout=False, start_parameter_services=False)
        node.create_subscription(LowState, '/lowstate', callback, qos_profile_sensor_data)
        deadline = time.monotonic_ns()+4_000_000_000
        while not seen and time.monotonic_ns() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
        if not seen:
            print('未收到 /lowstate，未占用雷达端口。')
            return 3
        print('收到 /lowstate，发布者', node.count_publishers('/lowstate'), '开始 6 秒联合只读检查。')
        return measure(host, lidar, lambda: rclpy.spin_once(node, timeout_sec=.01), states)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
        print('已退出只读订阅。')


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
