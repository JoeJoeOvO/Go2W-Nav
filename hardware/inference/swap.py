"""Select one V3 checkpoint, simulate its exact export and install without starting a trial."""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HW = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HW), str(HW.parent / 'src')]
from inference import runtime as rt

FLAT = dict(terrain='flat', level=3, lifecycle='full', envelope='strict_flat',
            cap=1.5, flat_distance=3.0, use_flat_precheck_goal=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_digest():
    """Include uncommitted changes in the simulator, runtime and packaging."""
    sha = hashlib.sha256()
    for name in ('control', 'safety', 'perception', 'inference', 'sim2sim', 'scripts'):
        for path in sorted((HW / name).rglob('*')):
            if path.suffix in ('.py', '.cpp', '.hpp', '.bash', '.sh') or path.name == 'CMakeLists.txt':
                sha.update(path.relative_to(HW).as_posix().encode() + b'\0')
                sha.update(hashlib.sha256(path.read_bytes()).digest())
    # A changed training layout, sampler or scoring rule invalidates a prior simulation.
    for pattern in ("configs/planner/*.yaml", "configs/planner/terrains/*.yaml",
                    "src/go2w_nav/common/skill_components/envs/__init__.py",
                    "src/go2w_nav/planner/config.py", "src/go2w_nav/tasks/terrains/*.py",
                    "src/go2w_nav/tasks/navigation/*.py", "src/go2w_nav/tasks/terminations.py"):
        for path in sorted(HW.parent.glob(pattern)):
            sha.update(path.relative_to(HW.parent).as_posix().encode() + b'\0')
            sha.update(hashlib.sha256(path.read_bytes()).digest())
    return sha.hexdigest()


def write_json(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        tmp.replace(path)


def select(work, checkpoint, expected=None):
    # A failed selection must not leave the previous candidate silently installable.
    (work / 'selected.json').unlink(missing_ok=True)
    (work / 'simulation.json').unlink(missing_ok=True)
    from inference.export import export
    with tempfile.TemporaryDirectory(dir=work) as temp:
        stage = Path(temp) / 'bundle'
        export(stage, checkpoint=checkpoint, expected_sha256=expected)
        meta = rt.verify_export_bundle(stage)
        key = digest((stage / 'package.sha256').read_bytes())
        target = work / key
        if target.exists():
            rt.check(rt.verify_export_bundle(target) == meta and
                     digest((target / 'package.sha256').read_bytes()) == key, '缓存包内容不匹配')
        else:
            stage.rename(target)
        write_json(work / 'selected.json', dict(index=key, **meta['selection']))


def selected(work):
    path = work / 'selected.json'
    rt.check(path.is_file(), '未选定模型，请先运行 export 权重.pt')
    pin = json.loads(path.read_text())
    rt.check(re.fullmatch('[0-9a-f]{64}', pin['index']), '模型索引无效')
    folder = work / pin['index']
    meta = rt.verify_export_bundle(folder)
    rt.check(digest((folder / 'package.sha256').read_bytes()) == pin['index'] and
             pin == dict(index=pin['index'], **meta['selection']), '模型与导出记录不一致')
    return folder, pin, meta['models']['planner']


def simulate(work, folder, pin, terrain, level, *, training_lane=False, split='train',
             variant=0, map_seed=None, navigation_seed=None):
    report = work / 'simulation.json'
    flat = terrain == 'flat' and not training_lane
    if flat:
        rt.check((split, variant, map_seed, navigation_seed) == ('train', 0, None, None),
                 '平地布局参数需要同时指定 --training-lane')
        report.unlink(missing_ok=True)
        rt.check(level == FLAT['level'], '平地回归使用固定等级 3')
    from sim2sim.supervisor import run_onboard_sim2sim
    settings = FLAT if flat else dict(terrain=terrain, level=level, lifecycle='full',
                                      envelope='parkour', cap=1.5, split=split, variant=variant,
                                      map_seed=map_seed, navigation_seed=navigation_seed)
    code = code_digest()
    result = asdict(run_onboard_sim2sim(folder, **settings))
    rt.check(code == code_digest() and pin == selected(work)[1], '仿真期间代码或模型发生变化')
    write_json(report if flat else work / 'terrain.json',
               dict(model=pin, code=code, settings=settings, result=result))
    print(f"{terrain}  结束原因 {result['stop_reason']}  停车 {result['park_status']}  "
          f"终点误差 {result['final_goal_dist_m']} m  模拟回读 "
          f"{result['native_matched_echoes']}/{result['native_writes']}")
    if result.get('training_outcome') is not None:
        print('训练规则判定', result['training_outcome'])
    if result.get('motion_detail'):
        print(result['motion_detail'])
    rt.check(result['success'], '本次仿真未通过，请查看仿真记录')
    print('3 米平地部署回归通过。' if flat else '部署流程仿真通过。地形通关请看训练规则判定，不能替代平地部署回归。')


def install(work, folder, pin, dry_run):
    report = work / 'simulation.json'
    rt.check(report.is_file(), '尚未完成当前模型的 3 米平地回归，请先运行 simulate')
    record = json.loads(report.read_text())
    r = record['result']
    rt.check(record['model'] == pin and record['code'] == code_digest() and record['settings'] == FLAT
             and r['success'] is True and r['abi'] == rt.ABI and r['planner_name'] == 'planner'
             and r['terrain'] == 'flat' and r['lifecycle'] == 'full' and r['envelope_mode'] == 'strict_flat'
             and r['native_cpp_loop'] is True and r['native_writes'] == r['native_matched_echoes'] > 6000
             and r['park_status'] == 'observed_quiet' and r['stop_reason'] == 'cycle_complete',
             '模型、部署代码或平地回归结果不符，请重新运行 simulate')
    pkg = 'trt-' + digest((folder / 'package.sha256').read_bytes() +
                          (HW / 'inference/build.bash').read_bytes())[:16]
    print('目标推理包', pkg, flush=True)
    steps = [('infer_build', str(folder)), ('infer_setup', pkg), ('infer_check', pkg),
             ('control_build', 'field-build'), ('insert_build', pkg)]
    if dry_run:
        subprocess.run(['bash', str(HW / 'scripts/infer_build.sh'), str(folder), '--local-only'], cwd=HW,
                       env=dict(os.environ, GO2W_EXPECTED_TRT=pkg), check=True)
        print('仅本地预览，未连接设备。计划顺序', ' → '.join(name for name, _ in steps))
        return
    for name, arg in steps:
        rt.check(code_digest() == record['code'] and selected(work)[1] == pin, '更新期间部署文件变化，已中止')
        subprocess.run(['bash', str(HW / 'scripts' / (name + '.sh')), arg], cwd=HW,
                       env=dict(os.environ, GO2W_EXPECTED_TRT=pkg), check=True)
    print('已更新循环待命入口，未启动机器人。')


def main():
    parser = argparse.ArgumentParser(prog='bash hardware/deploy.sh')
    commands = parser.add_subparsers(dest='command', required=True)
    exp = commands.add_parser('export', help='选择可信 V3 单地形或 Mixed 权重')
    exp.add_argument('checkpoint', type=Path)
    exp.add_argument('--sha256', help='可选，核对权重来源给出的 SHA-256')
    sim = commands.add_parser('simulate', help='本地 MuJoCo 闭环验证')
    from sim2sim.terrain import add_terrain_args
    add_terrain_args(sim)
    sim.add_argument('--training-lane', action='store_true', help='平地按训练等级生成，结果不作为部署凭证')
    from sim2sim import batch
    batch.add_args(commands.add_parser('batch', help='本地批量地形验收，不生成上机凭证'))
    up = commands.add_parser('update_model', help='更新机载模型及配套程序，不启动控制')
    up.add_argument('--dry-run', action='store_true', help='仅本地核对并预览，不连接 Orin')
    args = parser.parse_args()
    if args.command == 'batch':
        jobs = batch.plan(args)
        if args.dry_run:
            return
    work = Path(os.environ.get('GO2W_SWAP_DIR', HW.parent / 'outputs/hardware/planner')).resolve()
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (work / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == 'export':
            select(work, args.checkpoint, args.sha256)
        folder, pin, model = selected(work)
        print(f"V3 {model['terrain']}  第 {model['iteration']} 轮  Gait ±{model['gait_vx_max']} m/s  "
              f"导航 v{model['navigation_version']}  SHA-256 {model['sha256']}", flush=True)
        if args.command == 'simulate':
            simulate(work, folder, pin, args.terrain, args.level, training_lane=args.training_lane,
                     split=args.split, variant=args.variant, map_seed=args.map_seed, navigation_seed=args.navigation_seed)
        elif args.command == 'batch':
            code = code_digest()

            def check_current():
                rt.check(code == code_digest() and pin == selected(work)[1], '批次期间代码或模型发生变化')

            raise SystemExit(batch.run(work, folder, pin, jobs, code, check_current, write_json))
        elif args.command == 'update_model':
            install(work, folder, pin, args.dry_run)
        else:
            print('已选定本地候选包', folder)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        sys.exit(f'未完成 {exc}')
