"""Attended flat trials. Only a verified handback permits another standby."""
import argparse
import fcntl
import hashlib
import ipaddress
import os
from pathlib import Path
import re
import runpy
import secrets
import subprocess
import sys
import time
import traceback

ROOT = Path('/home/unitree/Go2W-Parkour')
BASE = ROOT / 'standalone-v1'
LOGS = ROOT / 'logs/flat'
SELF = Path(__file__).resolve()
PYTHON = ROOT / '.venv/bin/python'
TMUX = ['/usr/bin/tmux', '-f', '/dev/null', '-S', str(BASE / '.flat-tmux')]
SITE_RISE = 'WAIT_SITE_RISE_F1 factory=ai-w time_limit_s=none'
LOOP = 'remote-rise-loop'
LOOP_MODES = (LOOP, LOOP + '-zero-session')


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    """Validate the exact adapter and its three bound components before import."""
    pins = SELF.with_name('pins')
    version = hashlib.sha256(SELF.read_bytes() + pins.read_bytes()).hexdigest()[:16]
    check(SELF.parent == BASE / ('onboard-' + version), 'launcher version')
    name, sha, host, lidar = pins.read_text().splitlines()
    match = re.fullmatch(r'flat-([0-9a-f]{16})-([0-9a-f]{16})-([0-9a-f]{16})-([0-9a-f]{16})', name)
    check(match and str(ipaddress.IPv4Address(host)) == host and
          str(ipaddress.IPv4Address(lidar)) == lidar and host != lidar, 'pins')
    native, adapter, control, trt = match.groups()
    flat = BASE / name
    ctrl = BASE / ('control-' + control)
    slot = BASE / ('insert-' + native)
    package = ROOT / 'inference' / ('trt-' + trt)
    for path in (flat, ctrl, slot, package, LOGS):
        check(path.resolve() == path and path.is_dir() and path.stat().st_uid == os.getuid(), 'path')
    check(digest(flat / 'flat.py') == sha and sha[:16] == adapter, 'adapter digest')
    check((flat / 'components').read_text().splitlines() == list(map(str, (ctrl, slot, package))),
          'component binding')
    for folder, artifact in ((ctrl, 'build.sha256'), (slot, 'slot.sha256')):
        check(digest(folder / 'sources.sha256')[:16] == folder.name.split('-')[1], 'source ID')
        subprocess.run(['/usr/bin/sha256sum', '--quiet', '-c', 'sources.sha256', artifact],
                       cwd=folder, check=True)
    sys.path.insert(0, str(ctrl))
    mod = runpy.run_path(str(flat / 'flat.py'))
    check(mod.get('REMOTE_GOAL_M') == 3.0, 'flat goal mismatch')
    mod['checked_components'](slot, package)
    from inference.runtime import package as check_package
    check_package(package)
    return mod, slot, package, host, lidar


def run_round(mode):
    mod, slot, package, host, lidar = verify()
    print('BOUND', slot.name, package.name)
    try:
        result = mod['run_round'](
            slot, host, lidar, trt_package=package, site_confirmed=True,
            allow_zero_once=mode == LOOP + '-zero-session')
    except mod['StandbyEnded'] as exc:
        print('LOOP_END', str(exc))
        return False
    print('TRIAL_RESULT', result)
    check(result.get('factory_restored') is True and
          result.get('parking') == 'observed_quiet' and result.get('decisions', 0) > 0,
          'next standby denied')
    return True


def loop_session(folder, mode):
    # Only this single-threaded supervisor forks. Import DDS, CUDA and the
    # single-use native controller in the child, never in the supervisor.
    check(mode in LOOP_MODES, 'invalid loop mode')
    finish = folder / 'finish'
    n = 0
    while not finish.exists():
        check(os.isatty(0), 'lost terminal')
        n += 1
        print('ROUND_BEGIN', n, flush=True)
        rx, tx = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(rx)
            try:
                os.environ['GO2W_LOOP_FINISH'] = str(finish)
                repeat = run_round(mode)
                check(repeat is True or repeat is False, 'missing trial result')
                sys.stdout.flush()
                os.write(tx, b'R' if repeat else b'E')
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        os.close(tx)
        try:
            _, status_code = os.waitpid(pid, 0)
            # No signal, crash, bare exit(0) or historical log can re-arm.
            check(status_code == 0, 'round %d stopped, wait status %d' % (n, status_code))
            receipt = os.read(rx, 2)
        finally:
            os.close(rx)
        if receipt == b'E':
            return
        check(receipt == b'R', 'missing verified handback')
        print('ROUND_OK', n, 'factory_restored=1', flush=True)
    print('LOOP_END finish_requested')


def worker(folder):
    # A new terminal must claim a fresh, single-use request. No reuse after a
    # crash, reconnect, tmux respawn or reboot. Keep stdin on the private PTY.
    with (folder / 'trial.log').open('xb') as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    try:
        check(os.isatty(0) and os.environ.get('TMUX', '').startswith(TMUX[-1] + ','), 'private tty')
        ticket = folder / 'pending'
        mode, boot, stamp = ticket.read_text().splitlines()
        ticket.unlink()
        check(boot == boot_id() and 0 <= time.monotonic_ns() - int(stamp) < 5_000_000_000,
              'expired request')
        check(mode in LOOP_MODES, 'invalid request')
        with (LOGS / 'session.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print('SESSION', folder.name, mode, SELF.parent.name, 'tty', os.ttyname(0))
            loop_session(folder, mode)
    except BaseException:
        traceback.print_exc()
        print('EXIT_ERROR')
        raise SystemExit(1)
    print('EXIT_OK')


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def finish_loop(folder):
    log = (folder / 'trial.log').read_text(errors='replace')
    header = log.splitlines()[0].split()
    check(header[:2] == ['SESSION', folder.name] and header[2] in LOOP_MODES
          and header[3] == SELF.parent.name, 'wrong loop session')
    check(not log.endswith(('EXIT_OK\n', 'EXIT_ERROR\n')), 'session already closed')
    (folder / 'finish').touch(exist_ok=True)
    print('已请求结束循环。待命时退出，已接受的本轮仍须完成交还。此命令不能急停。')


def status(folder):
    # Historical WAIT lines never authorize a new trial.
    log = (folder / 'trial.log').read_text(errors='replace')
    print(log, end='')
    if not log.endswith(('EXIT_OK\n', 'EXIT_ERROR\n')):
        print('未取得完整退出结果，禁止据此按键或重复启动。')
        return 2
    return 0 if log.endswith('EXIT_OK\n') else 1


def launch(mode):
    check(mode in LOOP_MODES, 'invalid loop mode')
    check(os.isatty(0) and os.isatty(1), 'operator terminal required')
    print('到场趴稳后按当时朝向设置正前方 3 米目标。确认全程平地，另留停车和偏转余量。')
    print('接管和正常完成后的交还都要先回中松键 1 秒，短按一次 F1 松开，间隔 0.1–3 秒再按住 F1。')
    print('第二次按住满 2 秒即提交请求，随后松开。单独短按或单独长按不交接。')
    print('循环待命，每轮确认原厂恢复后，重新等待新的交接手势。三个待命阶段均无倒计时。')
    print('每轮均须有人值守。离场前确认循环已经退出。')
    print('接管后自动起立，可能延迟近 20 秒。站稳等待期间电机持续承重，全程保持防护。')
    print('站稳就绪至少 0.5 秒后单独短按 F1 松开才出发。其他普通按键忽略，L2+B 和故障保护仍有效。')
    print('正常行走、收腿并结束输出后，等待新的交还手势。请勿无人值守。')
    print('交还原厂可能自动起立。确认按键组合无冲突、现场全程防坠、独立急停有人值守。')
    phrase = 'REMOTE-RISE-3M-LOOP'
    if mode == LOOP + '-zero-session':
        phrase += '-ZERO-SESSION'
        print('本次循环会话的每一轮都允许无法逐包校验的零 CRC 点云参与控制。')
    check(input('仅本次授权请输入 ' + phrase + ' > ') == phrase, 'cancelled')
    folder = LOGS / secrets.token_hex(8)
    folder.mkdir()
    print('RUN_ID', folder.name, flush=True)
    ticket = folder / 'pending'
    ticket.write_text(f'{mode}\n{boot_id()}\n{time.monotonic_ns()}\n')
    env = dict(HOME=str(ROOT), PATH='/usr/bin:/bin', LANG='C.UTF-8', TERM='xterm',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_CACHE_DISABLE='1')
    try:
        subprocess.run(TMUX + ['new-session', '-d', '-s', 'flat', '-c', str(folder),
                               str(PYTHON), '-IBu', str(SELF), '_worker', folder.name],
                       env=env, check=True, timeout=5)
        end = time.monotonic() + 65
        log = folder / 'trial.log'
        while time.monotonic() < end:
            if log.exists():
                lines = log.read_text(errors='replace').splitlines()
                if lines and lines[-1] in ('EXIT_OK', 'EXIT_ERROR'):
                    status(folder)
                    return 1
                if lines and lines[-1] == SITE_RISE:
                    print('当前仍为原厂控制，尚未接管。')
                    print(SITE_RISE, flush=True)
                    return 0
            time.sleep(.1)
        print('未确认进入等待，禁止按键或重启，请查本次日志。')
        return 2
    finally:
        ticket.unlink(missing_ok=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser(LOOP).add_argument('--zero-crc-session', action='store_true')
    for name in ('status', 'finish-loop', '_worker'):
        commands.add_parser(name).add_argument('id')
    args = parser.parse_args()
    if args.command in ('status', 'finish-loop', '_worker'):
        check(re.fullmatch('[0-9a-f]{16}', args.id), 'invalid id')
        folder = LOGS / args.id
        check(folder.resolve() == folder, 'log path')
        if args.command == 'finish-loop':
            return finish_loop(folder)
        return status(folder) if args.command == 'status' else worker(folder)
    return launch(LOOP + ('-zero-session' if args.zero_crc_session else ''))


if __name__ == '__main__':
    sys.exit(main())
