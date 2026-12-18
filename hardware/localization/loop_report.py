"""Read an uncorrected FAST-LIO loop log on the workstation. No ROS or device I/O."""
import argparse
import sys
from dataclasses import dataclass

import numpy as np


def unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('方向向量无效')
    return v / length


def horizontal_basis(up, q):
    """Rows are projected initial lidar X, left and up, in the FAST-LIO frame."""
    w, x, y, z = unit(q)
    axis = np.array([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)])
    vertical = unit(up)
    left = unit(np.cross(vertical, axis))
    return np.stack((np.cross(left, vertical), left, vertical))


@dataclass
class Track:
    seconds: np.ndarray
    xyz: np.ndarray
    quat: np.ndarray
    up: np.ndarray

    def stopped_pose(self, start, end):
        mask = (self.seconds >= start) & (self.seconds < end)
        if mask.sum() < 10:
            raise ValueError('静止窗口不足 10 帧')
        q = self.quat[mask]
        aligned = np.where((q @ q[0])[:, None] < 0, -q, q)
        center = np.median(self.xyz[mask], axis=0)
        radius = np.max(np.linalg.norm(self.xyz[mask]-center, axis=1))
        return center, unit(np.median(aligned, axis=0)), radius

    def compare(self, windows):
        a, b, c, d = windows
        if not (0 <= a < b <= c < d <= self.seconds[-1]+0.1):
            raise ValueError('起终点窗口须按时间顺序给出且在日志范围内')
        start, qs, rs = self.stopped_pose(a, b)
        finish, qf, rf = self.stopped_pose(c, d)
        basis = horizontal_basis(self.up, qs)
        forward = basis @ horizontal_basis(self.up, qf)[0]
        yaw = np.degrees(np.arctan2(forward[1], forward[0]))
        delta = basis @ (finish - start)
        mask = (self.seconds >= a) & (self.seconds < d)
        return (self.xyz[mask]-start) @ basis.T, delta, yaw, (rs, rf)


def read_log(lines):
    pose, gravity, result = [], [], []
    for line in lines:
        if line.startswith('POSE '):
            pose.append(line.split()[1:])
        elif line.startswith('UP '):
            gravity.append(line.split()[1:])
        elif line.startswith('RESULT '):
            result.append(line.split())
    if len(gravity) != 1 or len(gravity[0]) != 3:
        raise ValueError('需要启动时静止的雷达 IMU 平均加速度 UP')
    if len(result) != 1 or len(result[0]) < 6 or result[0][:3] != ['RESULT', 'loop_diagnostic', 'frames'] or (
            result[0][4] != 'poses' or int(result[0][5]) != len(pose)):
        raise ValueError('未找到与位姿数量一致的完整回环记录')
    if len(pose) < 20 or any(len(row) != 9 for row in pose):
        raise ValueError('位姿数量不足或格式错误')
    stamps = np.array([row[:2] for row in pose], dtype=np.int64)
    values = np.array([row[2:] for row in pose], dtype=float)
    if (np.any(np.diff(stamps, axis=0) <= 0) or not np.isfinite(values).all()
            or np.max(np.abs(np.linalg.norm(values[:, 3:], axis=1)-1)) > 1e-3):
        raise ValueError('位姿时间、数值或四元数无效')
    up = unit(np.array(gravity[0], dtype=float))
    return Track((stamps[:, 1]-stamps[0, 1])*1e-9, values[:, :3], values[:, 3:], up)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('windows', type=float, nargs=4, metavar='SECONDS',
                        help='相对首帧接收时间，起点与终点各一对开始、结束秒数')
    args = parser.parse_args()
    track = read_log(sys.stdin)
    _, delta, yaw, radii = track.compare(args.windows)
    dt = np.diff(track.seconds)
    print('接收 %d 帧，最长间隔 %.3f s，超过 150 ms 共 %d 次' %
          (len(track.seconds), dt.max(), (dt > 0.15).sum()))
    print('起终点各自窗口内距中位位置最远 %.3f / %.3f m' % radii)
    print('返回相对起点，沿起始雷达 X 投影、向左、向上分别为 %.3f / %.3f / %.3f m' % tuple(delta))
    print('水平差 %.3f m，三维差 %.3f m，朝向差 %.2f 度' %
          (np.linalg.norm(delta[:2]), np.linalg.norm(delta), yaw))
    print('雷达内部 IMU 参考点，初始加速度估计竖直。未做闭合修正，未核对回位真值。')


if __name__ == '__main__':
    main()
