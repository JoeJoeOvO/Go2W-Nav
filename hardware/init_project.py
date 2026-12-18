"""Create only a fresh project under the shared unitree account. Run through setup_project.sh."""
import os
import pwd
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/unitree/Go2W-Parkour')
DIRS = ('drivers', 'localization', 'perception', 'robot', 'inference', 'models',
        'configs', 'scripts', 'data', 'logs', 'ros2_ws/src', '.home', '.cache', '.tmp',
        'logs/ros', 'logs/colcon', '.ros', '.colcon')
START = r'''#!/bin/bash
# Start a child only. Never source this file in the shared login shell.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    echo '请用 bash 启动，不要用 source。' >&2
    return 1
fi
set -eu
p=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$p"
exec /usr/bin/env -i HOME="$p/.home" USER="$(id -un)" LOGNAME="$(id -un)" \
    PATH=/usr/bin:/bin LANG=C.UTF-8 TERM="${TERM:-xterm}" \
    GO2W_ROOT="$p" TMPDIR="$p/.tmp" XDG_CACHE_HOME="$p/.cache" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_REQUIRE_VIRTUALENV=1 \
    ROS_HOME="$p/.ros" ROS_LOG_DIR="$p/logs/ros" COLCON_HOME="$p/.colcon" \
    ROS_DOMAIN_ID=67 ROS_LOCALHOST_ONLY=1 OPENBLAS_NUM_THREADS=1 \
    /bin/bash --noprofile --norc "$p/scripts/bootstrap.bash" "$@"
'''
BOOT = r'''#!/bin/bash
umask 077
cd "$GO2W_ROOT" || exit 1
if [[ -r /opt/ros/foxy/setup.bash ]]; then
    source /opt/ros/foxy/setup.bash </dev/null || exit 2
fi
overlay="$GO2W_ROOT/standalone-v1/localization/install/local_setup.bash"
if [[ -f "$overlay" ]]; then source "$overlay" </dev/null || exit 2; fi
export VIRTUAL_ENV="$GO2W_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PS1='(Go2W-Parkour) \w $ '
if [[ ${1:-} == --check ]]; then
    python3 -B - <<'CHECK'
import os, sys, site, importlib.util, pathlib
p = pathlib.Path(os.environ['GO2W_ROOT'])
assert pathlib.Path(sys.prefix) == p/'.venv' and sys.prefix != sys.base_prefix
assert not site.ENABLE_USER_SITE
assert os.environ['ROS_DOMAIN_ID']=='67' and os.environ['ROS_LOCALHOST_ONLY']=='1'
assert all(pathlib.Path(os.environ[k]).resolve().parent == p or
           p in pathlib.Path(os.environ[k]).resolve().parents
           for k in ['HOME','TMPDIR','ROS_HOME','ROS_LOG_DIR','COLCON_HOME','XDG_CACHE_HOME'])
print('项目目录',p)
print('Python',sys.version.split()[0],sys.prefix,'用户包已隔离')
print('ROS',os.environ.get('ROS_DISTRO','未加载'),'域',os.environ['ROS_DOMAIN_ID'],'仅本机',os.environ['ROS_LOCALHOST_ONLY'])
print('ROS Python 模块可见',importlib.util.find_spec('rclpy') is not None)
print('项目内 pip 可见',importlib.util.find_spec('pip') is not None)
print('检查通过，未启动驱动或控制节点。')
CHECK
    exit $?
fi
if [[ $# -ne 0 ]]; then echo '仅支持直接进入项目或 --check'; exit 2; fi
echo '已进入项目环境。用 exit 返回原终端。'
exec /bin/bash --noprofile --norc -i
'''
DOC = """# Go2W-Parkour 机载工作区

使用共享的 unitree 账号。请勿将密码、私钥或凭据放在此处。
在普通 SSH 窗口运行 bash /home/unitree/Go2W-Parkour/scripts/enter.sh 进入子终端。
运行 exit 退出，附加 --check 可只做环境核对。子终端中的 ~ 指向项目内 .home。
目录为脚本和数据分区。ros2_ws/src 用于项目自己的 ROS 2 包。
仅加载系统 Foxy 及本项目独立构建的消息包，默认使用本机 ROS 域 67。
进入项目环境不会启动驱动或控制器。独立工具入口为 standalone-v1/tools/onboard.bash。
状态读取仅通过独立入口启用域 0 的只读订阅。不要修改他人的禾赛驱动、启动项或时钟。
从普通 SSH 终端运行 bash /home/unitree/Go2W-Parkour/standalone-v1/tools/onboard.bash audit 可检查独立依赖。
同一账号仍能访问彼此文件。网络端口、硬件及算力仍共享。
"""

def create(root):
    if os.path.lexists(root):
        print('路径已存在，保留原样，未写入。',root)
        return 2
    os.umask(0o077)
    root.mkdir(mode=0o700)
    for d in DIRS:
        (root/d).mkdir(parents=True,exist_ok=True)
    for rel,data in [('README.md',DOC),('scripts/enter.sh',START),('scripts/bootstrap.bash',BOOT)]:
        f=root/rel
        with f.open('x',encoding='utf-8') as out:
            out.write(data)
        if rel.startswith('scripts/'):
            f.chmod(0o700)
    env=dict(PATH='/usr/bin:/bin',LANG='C.UTF-8',HOME=str(root/'.home'),TMPDIR=str(root/'.tmp'),
             XDG_CACHE_HOME=str(root/'.cache'),PYTHONDONTWRITEBYTECODE='1',PIP_NO_INDEX='1')
    target=root/'.venv'
    subprocess.run(['/usr/bin/python3','-IB','-m','venv','--without-pip',str(target)],
                   env=env,cwd=root,check=True)
    if (target/'bin/python3').is_file():
        # Use bundled wheels only where available. Never install system packages.
        subprocess.run([str(target/'bin/python3'),'-IB','-m','ensurepip','--default-pip'],
                       env=env, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return subprocess.call(['/bin/bash',str(root/'scripts/enter.sh'),'--check'],cwd=root,env=env)

if __name__=='__main__':
    home=Path(pwd.getpwuid(os.getuid()).pw_dir)
    if pwd.getpwuid(os.getuid()).pw_name!='unitree' or home!=ROOT.parent or home.resolve()!=home:
        sys.exit('用户名或主目录与预期不符，已停止。')
    if not Path('/opt/ros/foxy/setup.bash').is_file():
        sys.exit('未找到系统 Foxy 环境，未创建项目。')
    sys.exit(create(ROOT))
