"""Enforce project-only ROS overlays and library provenance without opening sensor ports."""
import importlib
import os
from pathlib import Path
import site
import subprocess
import sys

ROOT = Path('/home/unitree/Go2W-Parkour')
APP = ROOT/'standalone-v1'
WORK = APP/'localization'
INSTALL = WORK/'install'


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def allowed(path):
    p = Path(path).resolve()
    return any(p == base or base in p.parents for base in
               (APP, ROOT/'.venv', Path('/usr'), Path('/opt/ros/foxy'), Path('/lib'),
                Path('/lib64'), Path('/etc/alternatives')))


def audit():
    check(Path(sys.prefix) == ROOT/'.venv' and not site.ENABLE_USER_SITE, 'venv')
    check((os.getenv('ROS_DOMAIN_ID'), os.getenv('ROS_LOCALHOST_ONLY')) == ('67', '1'), 'domain')
    paths = list(sys.path)
    for name in ('LD_LIBRARY_PATH','AMENT_PREFIX_PATH','CMAKE_PREFIX_PATH','PYTHONPATH','COLCON_PREFIX_PATH'):
        paths.extend(os.getenv(name,'').split(':'))
    for path in filter(None,paths):
        check(allowed(path), '外部路径 '+path)
    print('独立环境路径检查通过，域 67 仅本机')
    from rclpy.serialization import serialize_message, deserialize_message
    for pkg, names in [('unitree_go', ('LowState','SportModeState')),
                       ('livox_ros_driver2', ('CustomPoint','CustomMsg'))]:
        mod = importlib.import_module(pkg+'.msg')
        check(INSTALL/pkg in Path(mod.__file__).resolve().parents, pkg+' 不是项目包')
        for name in names:
            typ = getattr(mod,name)
            check(isinstance(deserialize_message(serialize_message(typ()),typ),typ),name)
        print(pkg, '项目内编解码通过', mod.__file__)
    maps=Path('/proc/self/maps').read_text().splitlines()
    dds=WORK/'dds/install/lib'
    for soname in ('librmw_cyclonedds_cpp.so','libddsc.so.0.10.2'):
        check(any(line.endswith(str(dds/soname)) for line in maps), '未加载项目库 '+soname)
    print('当前进程已加载项目独立 CycloneDDS 0.10.2 和 ROS 接口')
    for line in maps:
        cols = line.split(maxsplit=5)
        if len(cols)==6 and cols[-1].startswith('/') and '.so' in cols[-1]:
            check(allowed(cols[-1]), '进程外部库 '+cols[-1])
    targets=[INSTALL/'fast_lio/lib/fast_lio/fastlio_mapping', WORK/'probe-build/probe',
             dds/'librmw_cyclonedds_cpp.so']
    for target in targets:
        check(allowed(target) and target.is_file(),str(target))
        data = subprocess.check_output(['/usr/bin/ldd',str(target)],text=True)
        check('not found' not in data, '缺少动态库 '+str(target))
        files = [s for s in data.split() if s.startswith('/')]
        for f in files:
            check(allowed(f),'外部动态库 '+f)
        print(target.name,'动态库路径通过',len(files))
    subprocess.run(['sha256sum','--quiet','-c','sources.sha256'],cwd=APP/'third_party',check=True)
    subprocess.run(['sha256sum','--quiet','-c','source.sha256'],cwd=WORK,check=True)
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=APP/'third_party/dds',check=True)
    print('第三方源码、编译源校验通过，未启动驱动或控制节点。')


if __name__=='__main__':
    audit()
