"""Local-only V3 model selection, binding, simulation and install failure tests."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

HW = Path(__file__).resolve().parents[2] / 'hardware'
sys.path.insert(0, str(HW))
from inference import runtime, swap
from inference.contract import validate
from inference.sequence import decode
from control.controller import Policy
from control.model import verified_models
from go2w_nav.planner.skill_interface.contracts import command_tensors, decode_command

FLAT = HW.parent / 'models/planner/v3/single/flat/checkpoint_000500.pt'
MIXED = HW.parent / 'models/planner/v3/mixed16384/checkpoint_002000.pt'


@pytest.mark.parametrize('limit', [1.5, 2.0])
def test_ranges_against_training(limit):
    u = torch.rand((48, 12), generator=torch.Generator().manual_seed(42)) * 2 - 1
    ref = decode_command(0, u, tensors=command_tensors(u, gait_vx_max=limit))
    np.testing.assert_allclose([decode(0, row, gait_vx_max=limit) for row in u.numpy()],
                               ref.numpy(), rtol=0, atol=1e-6)


def test_new_config_and_rejected_contracts(tmp_path):
    # Configuration compatibility fixture, not a retrained policy.
    saved = torch.load(FLAT, weights_only=True, map_location='cpu')
    saved['config']['course'].update(navigation_version=3, final_stop_speed=.2, strict_finish=True)
    saved['config']['gait_vx_max'] = 1.5
    fixture = tmp_path / 'fixture.pt'
    torch.save(saved, fixture)
    swap.select(tmp_path, fixture, hashlib.sha256(fixture.read_bytes()).hexdigest())
    folder, pin, spec = swap.selected(tmp_path)
    assert spec['terrain'] == 'flat' and spec['strict_finish'] and spec['final_stop_speed'] == .2
    with verified_models(folder, backend='onnx') as nets:
        policy = Policy(nets, [[2, 0, 0], [4, 0, 0]])
        assert policy.planner_name == 'planner' and policy.final_goal_only
        assert policy.h.gait_vx_max == 1.5
        assert set(k for k in nets if not k.startswith('__')) == {'gait', 'climb', 'planner'}
    with pytest.raises(ValueError, match='unknown planner'):
        with verified_models(folder, backend='onnx', planner_name='mixed'):
            pass
    with pytest.raises(ValueError, match='version or skills'):
        validate(dict(saved, skills=['0' * 64] * 2), abi='v3')
    for key, bad in [('disable_climb', True), ('gait_vx_max', 3), ('scan_delta', False)]:
        with pytest.raises(ValueError):
            validate(dict(saved, config=dict(saved['config'], **{key: bad})), abi='v3')
    swap.write_json(tmp_path / 'selected.json', dict(pin, config_sha256='0' * 64))
    with pytest.raises(ValueError, match='导出记录'):
        swap.selected(tmp_path)
    swap.write_json(tmp_path / 'selected.json', pin)
    (folder / 'planner.onnx').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='SHA-256 planner.onnx'):
        swap.selected(tmp_path)
    with pytest.raises(ValueError, match='Planner SHA-256'):
        swap.select(tmp_path, fixture, '0' * 64)
    assert not (tmp_path / 'selected.json').exists()


@pytest.fixture(scope='module')
def mixed(tmp_path_factory):
    work = tmp_path_factory.mktemp('v3_mixed')
    swap.select(work, MIXED)
    folder, pin, model = swap.selected(work)
    assert model['gait_vx_max'] == 2 and model['navigation_version'] == 2
    assert model['terrain'] == 'mixed16' and model['sha256'] == runtime.PLANNERS['mixed']
    return work, folder, pin


def test_full_sim_and_guarded_update(mixed, monkeypatch):
    pytest.importorskip('mujoco')
    work, folder, pin = mixed
    with pytest.raises(ValueError, match='先运行 simulate'):
        swap.install(work, folder, pin, True)
    swap.simulate(work, folder, pin, 'flat', 3)
    swap.install(work, folder, pin, True)  # Local shell whitelist and package ID only.
    report = work / 'simulation.json'
    record = json.loads(report.read_text())
    calls = []

    def fake_run(argv, **kwargs):
        name = Path(argv[1]).stem
        assert kwargs['check']
        if name in ('infer_setup', 'infer_check', 'insert_build'):
            assert argv[2] == kwargs['env']['GO2W_EXPECTED_TRT']
        calls.append(name)
        if name == 'infer_check' and fail:
            raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(swap.subprocess, 'run', fake_run)
    for bad in (dict(record, code='changed'), dict(record, model={}),
                dict(record, result=dict(record['result'], success=False)),
                dict(record, result=dict(record['result'], native_matched_echoes=0))):
        swap.write_json(report, bad)
        with pytest.raises(ValueError, match='平地回归'):
            swap.install(work, folder, pin, False)
    assert not calls
    swap.write_json(report, record)
    fail = True
    with pytest.raises(subprocess.CalledProcessError):
        swap.install(work, folder, pin, False)
    assert calls == ['infer_build', 'infer_setup', 'infer_check']
    calls.clear()
    fail = False
    swap.install(work, folder, pin, False)
    assert calls == ['infer_build', 'infer_setup', 'infer_check', 'control_build', 'insert_build']


def test_reusable_bundle_and_runner_without_network(mixed, tmp_path):
    """Execute actual shell packaging twice using only a local mock filesystem and fake engines."""
    _, folder, _ = mixed
    fake = tmp_path / 'hw'
    scripts = fake / 'scripts'
    scripts.mkdir(parents=True)
    dst = tmp_path / 'target/inference'
    dst.mkdir(parents=True)
    (fake / 'inference').mkdir()
    for file in ('runtime.py', 'check.bash'):
        shutil.copy(HW / 'inference' / file, fake / 'inference')
    # Neither device configuration nor any real connection helper is copied.
    (scripts / 'lio_connection.bash').write_text('cd "$(dirname "$0")/.."\nlio_ssh() { bash -c "$1"; }\n')
    for name in ('infer_build.sh', 'infer_setup.sh'):
        source = (HW / 'scripts' / name).read_text()
        (scripts / name).write_text(source.replace('/home/unitree/Go2W-Parkour/inference', str(dst)))
    build = (HW / 'inference/build.bash').read_text()
    tool = tmp_path / 'fake-trtexec'
    tool.write_text('#!/bin/bash\nfor arg; do case "$arg" in --saveEngine=*) echo mock > "${arg#*=}";; esac; done\necho PASSED\n')
    tool.chmod(0o700)
    local = fake / 'inference/build.bash'
    local.write_text(build.replace('/usr/src/tensorrt/bin/trtexec', str(tool)))
    pkg = 'trt-' + swap.digest((folder / 'package.sha256').read_bytes() + local.read_bytes())[:16]
    for _ in range(2):
        for name, arg in [('infer_build.sh', folder), ('infer_setup.sh', pkg)]:
            subprocess.run(['bash', scripts / name, arg], cwd=fake, check=True)
        assert runtime.package(dst / pkg)['selection']['checkpoint_sha256'] == mixed[2]['checkpoint_sha256']
    assert len(list((dst / pkg).glob('runner-*'))) == 1
    (dst / pkg / 'planner.engine').write_bytes(b'changed')
    assert subprocess.run(['bash', scripts / 'infer_build.sh', folder], cwd=fake).returncode != 0
