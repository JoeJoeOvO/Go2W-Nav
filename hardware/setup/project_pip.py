"""Transfer a hash-pinned PyPI wheel in memory to a project-only Orin environment."""
from pathlib import Path
from urllib.request import urlopen
import base64
import hashlib
import sys

url='https://files.pythonhosted.org/packages/c9/bc/b7db44f5f39f9d0494071bddae6880eb645970366d0a200022a1a93d57f5/pip-25.0.1-py3-none-any.whl'
digest='c46efd13b6aa8279f33f2864459c8ce587ea6a1a59ee20de055868d8f7688f7f'
remote = r'''
import base64,hashlib,os,subprocess,sys,tempfile
from pathlib import Path
root=Path('/home/unitree/Go2W-Parkour')
venv=root/'.venv'
os.umask(0o077)
if sys.prefix!=str(venv) or sys.prefix==sys.base_prefix or venv.resolve()!=venv:
    sys.exit('项目环境路径不符，停止。')
os.chdir(root)
for sub in ('.tmp','.home','.cache','scripts/enter.sh','scripts/bootstrap.bash'):
    f=root/sub
    if f.resolve()!=f or not f.exists():
        sys.exit('项目路径发生变化，停止。')
if hashlib.sha256(wheel).hexdigest()!=digest:
    sys.exit('传输校验失败。')
env=dict(PATH='/usr/bin:/bin',LANG='C.UTF-8',HOME=str(root/'.home'),TMPDIR=str(root/'.tmp'),
         XDG_CACHE_HOME=str(root/'.cache'),PIP_CONFIG_FILE='/dev/null',PYTHONDONTWRITEBYTECODE='1')
python=str(venv/'bin/python3')
with tempfile.TemporaryDirectory(dir=root/'.tmp') as td:
    path=Path(td)/'pip-25.0.1-py3-none-any.whl'
    path.write_bytes(wheel)
    subprocess.run([python,'-IB','-c',
        'import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module("pip",run_name="__main__")',
        str(path),'--require-virtualenv','--no-cache-dir','--disable-pip-version-check',
        'install','--no-index','--no-deps','--no-compile',str(path)],env=env,check=True)
subprocess.run([python,'-IB','-m','pip','--version'],env=env,check=True)
subprocess.run(['/bin/bash',str(root/'scripts/enter.sh'),'--check'],env=env,check=True)
smoke="""
source /opt/ros/foxy/setup.bash </dev/null || exit 2
export ROS_DOMAIN_ID=67 ROS_LOCALHOST_ONLY=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python3 -B -c 'import rclpy;print("rclpy import OK")'
"""
result=subprocess.run(['/bin/bash','--noprofile','--norc','-c',smoke],env=env)
if result.returncode:
    print('ROS Python 依赖待核对，未修改系统包。')
'''
def payload():
    with urlopen(url,timeout=20) as f:
        wheel=f.read(2500000)
    if hashlib.sha256(wheel).hexdigest()!=digest:
        raise SystemExit('本地校验失败，停止。')
    return 'import base64\ndigest='+repr(digest)+'\nwheel=base64.b64decode('+repr(base64.b64encode(wheel))+')\n'+remote

if __name__=='__main__':
    sys.stdout.write(payload())
