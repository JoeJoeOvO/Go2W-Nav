"""Inspect the project environment with synthetic samples only, without a ROS node."""
import importlib.util
import os
from pathlib import Path
import site
import subprocess
import sys


def cloud():
    import numpy as np
    points = np.array([[1000, -2000, 500], [0, 0, 0]], dtype='<i4')
    xyz = np.frombuffer(points.tobytes(), dtype='<i4').reshape(-1, 3)
    valid = xyz[xyz.any(axis=1)].astype(np.float32) * 0.001
    if valid.shape != (1, 3) or not np.allclose(valid[0], [1, -2, 0.5]):
        raise ValueError('合成坐标换算失败')
    return '模拟点坐标换算通过，版本 ' + np.__version__


def message(package, name):
    from importlib import import_module
    from rclpy.serialization import serialize_message, deserialize_message
    cls = getattr(import_module(package + '.msg'), name)
    msg = deserialize_message(serialize_message(cls()), cls)
    if not isinstance(msg, cls):
        raise ValueError('消息类型不符')
    return '内存编解码通过'


def report(label, fn, *args):
    try:
        print(label, fn(*args))
    except Exception as exc:
        print(label, '待核对', type(exc).__name__, str(exc).split('\n')[0][:120])


def probe_unitree():
    """Try only the installed message package in a disposable child process."""
    if importlib.util.find_spec('unitree_go') is not None:
        return
    install = Path('/home/unitree/cyclonedds_ws/install')
    paths = [base / sub / 'python3.8' / suffix
             for base in (install / 'unitree_go', install)
             for sub in ('lib', 'local/lib')
             for suffix in ('site-packages', 'dist-packages')
             if (base / sub / 'python3.8' / suffix / 'unitree_go/msg').is_dir()]
    if len(paths) != 1:
        print('原厂消息目录候选数', len(paths), '跳过额外检查。')
        return
    package = paths[0]
    lib = package.parents[2] / 'lib'
    if lib.parent.name == 'local':
        lib = lib.parent.parent / 'lib'
    env = os.environ.copy()
    for key, folder in [('PYTHONPATH', package), ('LD_LIBRARY_PATH', lib)]:
        env[key] = os.pathsep.join(filter(None, [env.get(key), str(folder)]))
    print('=== 仅子进程临时读取原厂消息包 ===', package, flush=True)
    code = """
from rclpy.serialization import serialize_message, deserialize_message
from unitree_go.msg import LowState, SportModeState
for cls in (LowState, SportModeState):
    msg = deserialize_message(serialize_message(cls()), cls)
    if not isinstance(msg, cls):
        raise ValueError('消息类型不符')
    print(cls.__name__, '内存编解码通过')
"""
    result = subprocess.run([sys.executable, '-B', '-c', code], env=env, cwd='/',
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        print('原厂消息临时检查待核对', result.returncode, result.stderr.strip()[-180:])
    else:
        print(result.stdout.strip())


def main():
    root = Path('/home/unitree/Go2W-Parkour')
    if (Path(sys.prefix) != root/'.venv' or sys.prefix == sys.base_prefix
            or site.ENABLE_USER_SITE or os.getenv('ROS_DOMAIN_ID') != '67'
            or os.getenv('ROS_LOCALHOST_ONLY') != '1' or os.getenv('ROS_DISTRO') != 'foxy'):
        sys.exit('项目环境不匹配，停止。')
    print('=== 仅合成数据，无实机采集 ===')
    report('NumPy', cloud)
    for package, name in [('sensor_msgs', 'PointCloud2'), ('sensor_msgs', 'Imu'),
                          ('nav_msgs', 'Odometry'), ('unitree_go', 'LowState'),
                          ('unitree_go', 'SportModeState')]:
        report(name, message, package, name)
    try:
        probe_unitree()
    except (OSError, subprocess.TimeoutExpired) as exc:
        print('原厂消息检查未完成', type(exc).__name__)
    print('=== 仅查可见性，未加载模型或使用 GPU ===')
    for name in ('torch', 'tensorrt', 'onnxruntime', 'livox_ros_driver2'):
        print(name, '可见' if importlib.util.find_spec(name) else '项目内未找到')
    pkgs = ['libnvinfer8', 'python3-libnvinfer', 'cuda-cudart-11-4', 'python3-numpy']
    result = subprocess.run(['/usr/bin/dpkg-query', '-W', '-f=${Status} ${Package} ${Version}\\n', *pkgs],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    versions = [s[21:] for s in result.stdout.splitlines() if s.startswith('install ok installed ')]
    print('系统包记录', ', '.join(versions) or '未查到指定版本')
    print('只读检查结束，未启动节点。')


if __name__ == '__main__':
    main()
