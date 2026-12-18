"""Measure raw LowState coverage in a time-limited, subscription-only process."""
from collections import Counter
import math
import os
from pathlib import Path
import site
import sys
import time

STEP = 20_000_000
STEPS = 300


def usable(msg):
    # First 16 slots are candidates only. Do not reorder, calibrate or command them.
    motors, imu = msg.motor_state, msg.imu_state
    q = imu.quaternion
    if len(motors) < 16 or len(q) != 4 or not (0.95 <= sum(x*x for x in q) <= 1.05):
        return False
    if any(not (math.isfinite(m.q) and math.isfinite(m.dq)) for m in motors[:16]):
        return False
    return all(len(v) == 3 and all(map(math.isfinite, v))
               for v in (imu.gyroscope, imu.accelerometer))


def fields(msg):
    imu = msg.imu_state
    return (tuple((m.q, m.dq) for m in msg.motor_state[:16]), tuple(imu.quaternion),
            tuple(imu.gyroscope), tuple(imu.accelerometer))


class Samples:
    def __init__(self, steps=STEPS):
        self.start = None
        self.bins = [0] * steps
        self.fresh = [0] * steps
        self.accepted = []
        self.highest = None
        self.same_values = 0
        self.changed_values = 0
        self.previous = None
        self.ticks = []
        self.times = []
        self.slots = set()
        self.invalid = 0

    def take(self, msg):
        now = time.monotonic_ns()
        if self.start is None:
            self.start = now
        index = (now - self.start) // STEP
        if index >= len(self.bins):
            return
        self.times.append(now)
        tick = int(msg.tick)
        if self.ticks and tick == self.ticks[-1]:
            if fields(msg) == fields(self.previous):
                self.same_values += 1
            else:
                self.changed_values += 1
        self.previous = msg
        self.ticks.append(tick)
        self.slots.add(len(msg.motor_state))
        if usable(msg):
            self.bins[index] += 1
            # A late packet followed by an old value is still stale. Do not
            # silently rebase the counter on reset or assume a wrap period.
            if self.highest is None or tick > self.highest:
                self.highest = tick
                self.fresh[index] += 1
                self.accepted.append(now)
        else:
            self.invalid += 1

    def ages(self):
        # Time since the latest qualifying callback at each window end.
        # Receive time only, not latency from acquisition to the robot.
        pos, ages = 0, []
        for i in range(len(self.fresh)):
            end = self.start + (i+1)*STEP
            if self.fresh[i]:
                pos += self.fresh[i]
                ages.append((end-self.accepted[pos-1])/1e6)
        return sorted(ages)

    def report(self):
        print('/lowstate 收到 %d 条，%.1f 条/秒，槽位 %s，数值检查未通过 %d 条' %
              (len(self.times), len(self.times)*1e9/(STEP*len(self.bins)), sorted(self.slots), self.invalid))
        if len(self.times) >= 2:
            gaps = sorted((y-x)/1e6 for x,y in zip(self.times, self.times[1:]))
            dt = [y-x for x,y in zip(self.ticks, self.ticks[1:])]
            print('回调间隔 P95/最大 %.2f/%.2f ms' % (gaps[math.ceil(.95*len(gaps))-1], gaps[-1]))
            print('相邻 tick 相同 %d 次（关节和 IMU 字段相同 %d、不同 %d），倒退 %d 次' %
                  (dt.count(0), self.same_values, self.changed_values, sum(d < 0 for d in dt)))
            print('tick 增量及次数（最多列 6 种）', Counter(dt).most_common(6))
            for i in [i for i,d in enumerate(dt) if d <= 0][:3]:
                print('  异常附近 tick', self.ticks[max(i-1,0):i+3],
                      '两次回调相隔 %.3f ms' % ((self.times[i+1]-self.times[i])/1e6))
        print('数值合格且 tick 严格递增 %d 条，按 tick 规则排除 %d 条' %
              (len(self.accepted), sum(self.bins)-len(self.accepted)))
        for stride in (1, 5):
            counts = [sum(self.fresh[i:i+stride]) for i in range(0, len(self.fresh), stride)]
            print('%d ms 窗口 %d 个，递增消息最少/最多 %d/%d 条，空窗 %d' %
                  (stride*20, len(counts), min(counts), max(counts), counts.count(0)))
        ages = self.ages()
        if ages:
            print('20 ms 非空窗末距最新合格回调 P95/最大 %.2f/%.2f ms' %
                  (ages[math.ceil(.95*len(ages))-1], ages[-1]))


def main():
    root = Path('/home/unitree/Go2W-Parkour/.venv')
    if Path(sys.prefix) != root or site.ENABLE_USER_SITE or sys.prefix == sys.base_prefix:
        sys.exit('未进入指定项目 Python，停止。')
    import numpy as np
    if root not in Path(np.__file__).resolve().parents:
        sys.exit('NumPy 来源与项目不符，停止。')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from unitree_go.msg import LowState
    print('临时只读进程，项目 NumPy', np.__version__, 'ROS 域', os.getenv('ROS_DOMAIN_ID', '0'),
          '仅本机', os.getenv('ROS_LOCALHOST_ONLY', '0'))
    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node('go2w_project_state_%d' % os.getpid(),
                                 enable_rosout=False, start_parameter_services=False)
        samples = Samples(600)
        print("等待首条 /lowstate，随后只读统计 12 秒。")
        node.create_subscription(LowState, '/lowstate', samples.take, qos_profile_sensor_data)
        deadline = time.monotonic_ns()+4_000_000_000
        while samples.start is None and time.monotonic_ns() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
        if samples.start is None:
            print('等待 4 秒未收到 /lowstate，发布者', node.count_publishers('/lowstate'))
            return 3
        while time.monotonic_ns() < samples.start + STEP*len(samples.bins):
            rclpy.spin_once(node, timeout_sec=.02)
        print('发布者', node.count_publishers('/lowstate'))
        samples.report()
        return 0 if samples.accepted else 3
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
        print('已退出只读订阅。')


if __name__ == '__main__':
    sys.exit(main())
