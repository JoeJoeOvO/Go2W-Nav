"""Download on the workstation. Emit a checked installer for the project interpreter."""
import base64
import hashlib
from urllib.request import urlopen

NAME = 'numpy-1.23.5-cp38-cp38-manylinux_2_17_aarch64.manylinux2014_aarch64.whl'
URL = 'https://files.pythonhosted.org/packages/bf/d1/1017fe3f5d65c4fe054a793f18f940d913868bb2846a02d3f6244a829a30/' + NAME
SHA = '92c8c1e89a1f5028a4c6d9e3ccbe311b6ba53694811269b992c0b224269e2398'
SIZE = 13987596

REMOTE = r'''
import base64, hashlib, importlib.util, os, platform, site, subprocess, sys, tempfile
from pathlib import Path

def install_numpy():
    root = Path('/home/unitree/Go2W-Parkour')
    venv = root/'.venv'
    tmp = root/'.tmp'
    if (Path(sys.prefix) != venv or sys.base_prefix == sys.prefix or site.ENABLE_USER_SITE
            or venv.resolve() != venv or tmp.resolve() != tmp or not tmp.is_dir()
            or sys.version_info[:2] != (3, 8) or platform.machine() != 'aarch64'):
        sys.exit('需要 Orin 上指定的 Python 3.8 项目环境，停止。')
    if importlib.util.find_spec('numpy') is not None:
        print('已有 NumPy，跳过安装，保留原版本。')
        return
    wheel = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(wheel).hexdigest() != digest:
        sys.exit('传输校验失败，未安装。')
    os.umask(0o077)
    env = dict(PATH='/usr/bin:/bin', LANG='C.UTF-8', HOME=str(root/'.home'),
               TMPDIR=str(tmp), XDG_CACHE_HOME=str(root/'.cache'), PIP_CONFIG_FILE='/dev/null')
    with tempfile.TemporaryDirectory(dir=tmp) as folder:
        path = Path(folder)/filename
        path.write_bytes(wheel)
        subprocess.run([str(venv/'bin/python3'), '-IB', '-m', 'pip', '--require-virtualenv',
                        '--disable-pip-version-check', '--no-cache-dir', 'install', '--no-index',
                        '--no-deps', '--no-compile', str(path)], cwd=root, env=env, check=True)
    importlib.invalidate_caches()
    import numpy
    if venv not in Path(numpy.__file__).resolve().parents or numpy.__version__ != '1.23.5':
        sys.exit('项目内 NumPy 来源或版本未通过检查。')
    print('项目内 NumPy', numpy.__version__, numpy.__file__)

install_numpy()
del encoded
'''


def payload():
    with urlopen(URL, timeout=45) as response:
        wheel = response.read(SIZE + 1)
    if len(wheel) != SIZE or hashlib.sha256(wheel).hexdigest() != SHA:
        raise SystemExit('电脑端下载包校验失败，未安装。')
    return f'filename={NAME!r}\ndigest={SHA!r}\nencoded={base64.b64encode(wheel)!r}\n' + REMOTE


if __name__ == '__main__':
    print(payload())
