"""Project synthetic pose audit. No ROS initialization, interpolation or command path."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home/unitree/Go2W-Parkour/standalone-v1/localization/logs')
KEYS = ('x', 'y', 'z', 'qw', 'qx', 'qy', 'qz')


def read_frames(directory):
    path = (directory/'latest-synthetic/poses.log').resolve()
    if directory.resolve()!=directory or path.parent.parent!=directory or not path.parent.name.startswith('synthetic.'):
        raise ValueError('未找到项目模拟日志，请先运行 lio_replay.sh')
    if not path.is_file() or path.stat().st_size>2_000_000:
        raise ValueError('日志不存在或过大')
    rows=[]
    for line in path.read_text().splitlines():
        if line.startswith('POSE '):
            _,stamp,recv,*pose=line.split()
            if len(pose)!=7:
                raise ValueError('位姿格式错误')
            rows.append(dict(zip(KEYS,pose),stamp_ns=stamp,mono_in_ns=recv,mono_done_ns=recv,resets=0))
    if len(rows)<2:
        raise ValueError('不足两帧')
    return rows


def pose_changes(pos, quat):
    """Exercise the planner transform with the previous pose as a test reference."""
    w, x, y, z = quat.T
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    dx, dy, dz = np.diff(pos, axis=0).T
    angle = np.diff(yaw)
    raw = np.column_stack((c*dx+s*dy, -s*dx+c*dy, dz,
                           np.arctan2(np.sin(angle), np.cos(angle))))
    return np.clip(raw, -2., 2.)


def parse(rows):
    def ints(key):
        return np.array([int(row[key]) for row in rows], dtype=np.int64)
    stamp, received, done = map(ints, ('stamp_ns', 'mono_in_ns', 'mono_done_ns'))
    for key, values in [('传感器',stamp), ('处理开始',received), ('处理完成',done)]:
        if np.any(values < 0) or np.any(np.diff(values) <= 0):
            raise ValueError(key+'时间非严格递增')
    if np.any(received > done) or np.any(ints('resets') != 0):
        raise ValueError('处理时间倒置或存在重置，停止跨帧计算')
    poses = np.array([[float(row[k]) for k in KEYS] for row in rows], dtype=np.float64)
    if not np.isfinite(poses).all() or np.any(np.abs(np.linalg.norm(poses[:,3:],axis=1)-1) > .001):
        raise ValueError('位姿非有限或四元数模长异常')
    return stamp, done, poses


def previous_ages(done):
    # Treat completion as the earliest available instant, only on the host clock.
    if done[-1]-done[0] > 600_000_000_000:
        raise ValueError('回放范围超过十分钟')
    grid = np.arange(int(done[0]), int(done[-1])+1, 20_000_000, dtype=np.int64)
    latest = np.searchsorted(done, grid, side='right')-1
    return (grid-done[latest])/1e6


def replay(directory):
    rows = read_frames(directory)
    stamp, done, poses = parse(rows)
    delta = pose_changes(poses[:,:3], poses[:,3:])
    if not np.isfinite(delta).all():
        raise ValueError('位姿差异常')
    print('=== 本项目模拟房间位姿离线回放，无实时定位 ===')
    print('位姿 %d 条，传感器跨度 %.3f 秒，接收跨度 %.3f 秒' %
          (len(rows), (stamp[-1]-stamp[0])/1e9, (done[-1]-done[0])/1e9))
    gaps = np.diff(done)/1e6
    print('接收间隔中位/P95/最大 %.2f/%.2f/%.2f ms，超过 150 ms %d 次' %
          (*np.percentile(gaps,[50,95,100]), np.count_nonzero(gaps>150)))
    print('相邻位姿差形状',delta.shape,'各列绝对值最大值',np.abs(delta).max(axis=0).round(5))
    ages = previous_ages(done)
    print('模拟 50 Hz 读取 %d 次，距最近接收记录中位/P95/最大 %.2f/%.2f/%.2f ms' %
          (len(ages), *np.percentile(ages,[50,95,100])))
    print('距上一条接收记录超过 40 ms 的读取 %d/%d 次' % (np.count_nonzero(ages>40),len(ages)))
    print('未使用未来帧，未插值。接收间隔不能代表采集延迟，无真实输入。')


if __name__ == '__main__':
    if sys.prefix != '/home/unitree/Go2W-Parkour/.venv':
        sys.exit('项目环境不符，停止。')
    try:
        replay(ROOT)
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as error:
        sys.exit('回放检查未完成：'+str(error)[:120])
