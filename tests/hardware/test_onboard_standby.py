"""Run the detached supervisor with a fake trial. No DDS, sensors or actuators."""
from pathlib import Path
import subprocess
import sys

import pytest


LAUNCHER = Path(__file__).resolve().parents[2] / 'hardware/control/stand/onboard.py'

# Use a fresh single-threaded interpreter, as tmux does. Never fork pytest
# after it has loaded other suites' numerical libraries.
HARNESS = r"""
from pathlib import Path
import os, runpy, sys

app, folder, scenario = sys.argv[1:]
folder = Path(folder)
ns = runpy.run_path(app)
g = ns['worker'].__globals__
trace = folder / 'attempts'
g['LOGS'] = folder.parent
g['os'].isatty = lambda fd: True
g['os'].ttyname = lambda fd: 'mock'
os.environ['TMUX'] = g['TMUX'][-1] + ',1,1'

class End(Exception):
    pass

def fake_run(*args, **kw):
    assert kw['site_confirmed'] and os.environ['GO2W_LOOP_FINISH'] == str(folder / 'finish')
    assert kw['allow_zero_once'] == (scenario == 'zero')
    with trace.open('a') as f:
        print(os.getpid(), file=f)
    i = len(trace.read_text().splitlines())
    assert i <= 3
    if scenario == 'finish':
        ns['finish_loop'](folder)
    if scenario == 'crash':
        os._exit(0)
    if scenario == 'stop':
        raise RuntimeError('L2+B')
    if scenario == 'ownership':
        raise RuntimeError('unexpected_writer')
    if i == 3:
        raise End('finish_requested')
    return dict(decisions=0 if scenario == 'no_walk' else 170,
                parking='timeout' if scenario == 'failed_park' else 'observed_quiet',
                factory_restored=scenario != 'unverified')

g['verify'] = lambda: (dict(run_round=fake_run, StandbyEnded=End),
                       Path('/mock/slot'), Path('/mock/package'), 'mock', 'mock')
mode = {'single':'remote-rise-zero-once','zero':'remote-rise-loop-zero-session',
        'invalid':'remote-rise-loop-zero-once'}.get(scenario, 'remote-rise-loop')
(folder / 'pending').write_text('%s\n%s\n%d\n' % (mode, ns['boot_id'](), g['time'].monotonic_ns()))
ns['worker'](folder)
"""


@pytest.mark.parametrize('scenario,count,success', [
    ('loop',3,True), ('zero',3,True), ('finish',1,True), ('single',0,False),
    ('no_walk',1,False), ('failed_park',1,False), ('unverified',1,False),
    ('stop',1,False), ('ownership',1,False), ('crash',1,False), ('invalid',0,False),
])
def test_loop_supervisor(tmp_path, scenario, count, success):
    folder = tmp_path / '1234567890abcdef'
    folder.mkdir()
    result = subprocess.run([sys.executable, '-IBu', '-c', HARNESS, str(LAUNCHER),
                             str(folder), scenario], timeout=10)
    log = (folder / 'trial.log').read_text()
    assert (result.returncode == 0) == success, log
    assert log.endswith('EXIT_OK\n' if success else 'EXIT_ERROR\n'), log
    trace = folder / 'attempts'
    pids = trace.read_text().splitlines() if trace.exists() else []
    assert len(pids) == len(set(pids)) == count, log
    if count == 3:
        assert log.count('ROUND_OK') == 2 and 'LOOP_END finish_requested' in log
    if scenario == 'finish':
        assert 'LOOP_END finish_requested' in log
    if scenario in ('single', 'invalid'):
        assert 'invalid request' in log and 'ROUND_BEGIN' not in log


@pytest.mark.parametrize('command', ['start', 'remote', 'remote-rise', 'probe', 'site-check'])
def test_removed_command(command):
    proc = subprocess.run([sys.executable, '-IBu', str(LAUNCHER), command],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
    assert proc.returncode == 2 and b'RUN_ID' not in proc.stdout
