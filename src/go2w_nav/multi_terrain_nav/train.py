"""python -m go2w_nav.multi_terrain_nav.train --terrain gap --headless --output outputs/planner/<new-run>"""
import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path


def main():
    from .config import NINE_FAMILIES, PlannerConfig, training_settings
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ae', type=Path, default=Path('outputs/sota_model/autoencoder/best.pt'))
    p.add_argument('--config', type=Path, help='JSON PlannerConfig overrides')
    p.add_argument('--terrain', choices=(*NINE_FAMILIES, 'mixed'), help='Fresh run only. One isolated course or mixed navigation')
    p.add_argument('--resume', type=Path)
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--save-interval', type=int, default=100)
    p.add_argument('--num-envs', type=int, help='Environments per rank')
    p.add_argument('--total-envs', type=int, help='Exact total over all ranks; mutually exclusive with --num-envs')
    p.add_argument('--distributed', action='store_true')
    p.add_argument('--seed', type=int)
    p.add_argument('--horizon', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--evaluate', action='store_true', help='Evaluate --resume without optimizer updates')
    p.add_argument('--eval-mode', choices=('mean', 'sample'), default='mean')
    p.add_argument('--eval-split', choices=('validation', 'test'), default='validation')
    p.add_argument('--eval-attempts', type=int, default=1, help='Completed target segments per isolated environment')
    p.add_argument('--eval-course', type=int, choices=range(5), default=3, help='Fixed distance stage C0-C4')
    p.add_argument('--eval-seed', type=int, default=1042)
    p.add_argument('--eval-level', type=int, default=2)
    p.add_argument('--eval-steps', type=int, default=1500)
    p.add_argument('--success-hold-steps', type=int, help='Evaluation only: override checkpoint arrival hold in control steps')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.iterations < 1 or args.save_interval < 1:
        p.error('iterations and save-interval must be positive')
    if args.evaluate and not args.resume:
        p.error('--evaluate requires --resume')
    if args.success_hold_steps is not None and (not args.evaluate or args.success_hold_steps < 1):
        p.error('--success-hold-steps requires evaluation and a positive step count')
    if args.resume and (args.terrain or args.config):
        p.error('Resume and evaluation inherit the checkpoint task and prior. Do not pass --terrain or --config')
    if args.eval_attempts < 1 or args.eval_steps < 1:
        p.error('Positive eval-attempts and eval-steps required')
    fresh = None
    if not args.resume:
        try:
            fresh = training_settings(json.loads(args.config.read_text()) if args.config else {}, args.terrain)
            PlannerConfig(**fresh).validate()
        except (ValueError, TypeError) as exc:
            p.error(str(exc))
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    if args.distributed != (world > 1):
        p.error('Use --distributed with multi-process torchrun')
    if args.total_envs is not None and args.num_envs is not None:
        p.error('Choose --total-envs or --num-envs')
    run_root = args.output
    if world > 1:
        local_rank = int(os.environ['LOCAL_RANK'])
        args.device = f'cuda:{local_rank}'
        # Vulkan uses physical GPU indices; CUDA renumbers the visible-device list.
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        if len(visible) > local_rank and visible[local_rank].strip().isdigit():
            args.kit_args += f' --/renderer/activeGpu={int(visible[local_rank])}'
        args.output = run_root / f'rank{rank}'
        if args.resume and args.resume.is_dir():
            args.resume = args.resume / f'rank{rank}' / 'last.pt'
    args.output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    env = None
    try:
        import numpy as np
        import torch
        if world > 1:
            from datetime import timedelta
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
            torch.distributed.init_process_group('nccl', timeout=timedelta(minutes=30))
        from .distributed import partition
        from .environment import NavigationEnv
        from .ppo import PlannerPPO, terrain_statistics
        from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder, load_autoencoder
        saved = torch.load(args.resume, weights_only=False, map_location='cpu') if args.resume else None
        settings = saved['config'].copy() if saved else fresh
        if saved:
            settings.setdefault('navigation_version', 1)
        for key in ('num_envs', 'seed', 'horizon', 'epochs', 'batch_size'):
            if getattr(args, key) is not None:
                settings[key] = getattr(args, key)
        if args.evaluate:
            settings.update(seed=args.eval_seed, initial_level=args.eval_level, curriculum=False,
                            split=args.eval_split if settings.get('terrain') else 'train')
            if args.success_hold_steps is not None:
                settings['success_hold_seconds'] = args.success_hold_steps * NavigationEnv.dt
            if settings.get('terrain'):
                settings['initial_course'] = args.eval_course
        if args.total_envs is not None:
            total = args.total_envs
        elif args.num_envs is not None:
            total = args.num_envs * world
        elif args.evaluate:
            total = (1 if settings.get('terrain') else 9) * world
        else:
            total = settings.get('total_envs') or settings.get('num_envs', 36) * world
        minimum = 1 if settings.get('terrain') else 9
        if total < minimum * world:
            raise ValueError(f'Need at least {minimum} environments per rank')
        local_envs, offset = partition(total, world, rank)
        settings.update(num_envs=local_envs, total_envs=total, world_size=world, rank=rank, env_offset=offset)
        config = PlannerConfig(**settings)
        config.validate()
        if config.split != 'train' and not args.evaluate:
            raise ValueError('Cannot train on a held-out split')
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if saved:
            ae_checkpoint = saved['autoencoder']
            state = ae_checkpoint['model']
            decoder = ActionAutoencoder(state['mean'], state['scale'], ae_checkpoint['latent_dim']).to(args.device)
            decoder.load_state_dict(state)
            ae_hash = saved['ae_sha256']
        else:
            decoder, ae_checkpoint = load_autoencoder(args.ae, args.device)
            ae_hash = hashlib.sha256(args.ae.read_bytes()).hexdigest()
        if decoder.latent_dim not in (8, 12, 16):
            raise ValueError('Supported Planner latent dimensions: 8, 12, 16')
        decoder.eval().requires_grad_(False)
        env = NavigationEnv(config, decoder, ae_checkpoint, args.device)
        runner = PlannerPPO(env, args.output, ae_checkpoint, ae_hash)
        runner.configure_flow(saved.get('flow') if saved else None, saved.get('flow_sha256') if saved else None)
        if not args.evaluate:
            runner.configure_support(saved.get('latent_support') if saved else None)
        if saved and not args.evaluate:
            runner.restore(saved)
        (args.output / 'config.json').write_text(json.dumps(asdict(config), indent=2))
        from isaaclab.utils.io import dump_yaml
        dump_yaml(str(args.output / 'environment.yaml'), env.env.cfg)
        manifest = dict(terrain=config.terrain, split=config.split, seed=config.seed, rank=rank,
            state_dim=53 + (3 * decoder.latent_dim if config.conditional_flow else 0),
            family_counts=torch.bincount(env.family, minlength=9).tolist(),
            family_order=NINE_FAMILIES, initial_starts=env.robot.data.root_pos_w.cpu().tolist(),
            action_mode=args.eval_mode if args.evaluate else 'sample',
            state_dependent_std=config.state_dependent_std,
            forward_goal_curriculum=config.forward_goal_curriculum,
            conditional_flow=config.conditional_flow, history_length=3 if config.conditional_flow else 0, flow_activation=config.flow_activation, flow_gaussian_scale=config.flow_gaussian_scale, action_mapping=config.action_mapping, flow_bound=config.flow_bound, flow_sha256=runner.flow_sha256, latent_dim=decoder.latent_dim, latent_support_weight=config.latent_support_weight,
            latent_support_tau=runner.support.tau.cpu().tolist() if runner.support is not None else None,
            ae_sha256=ae_hash, action_interface=env.interface, proprio_joint_velocity_order=
            [env.robot.joint_names[i] for i in env.velocity_ids], actuator_types=
            {k: type(v).__name__ for k, v in env.robot.actuators.items()},
            control_hz=50, lidar_hz=10, success_hold_steps=round(config.success_hold_seconds / env.dt),
            occ_shape=list(env.occ.shape[1:]), device=str(env.device),
            torch=torch.__version__, numpy=np.__version__, code_sha256={
                str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.rglob('*.py')},
            resume=str(args.resume) if args.resume else None,
            mode='evaluation' if args.evaluate else 'training',
            initial_origins=env.terrain.env_origins.cpu().tolist(), initial_goals=env.goal.cpu().tolist(),
            limitations=['oracle pose for mapping and goal transform', 'approximate Mid360 scan',
                          'Frozen action AE does not by itself guarantee closed-loop skill retention'])
        if env.course:
            manifest.update(map_seed=config.map_seed, tiles=env.course.manifest(),
                            initial_tiles=env.course.tile.tolist(), initial_courses=env.course.stage.tolist(),
                            initial_yaws=env.course.yaw.tolist())
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        if args.evaluate:
            runner.policy.load_state_dict(saved['policy'])
            runner.policy.eval()
            episodes = []
            counts = [0] * config.num_envs
            with torch.no_grad():
                for step in range(1, args.eval_steps + 1):
                    latent = runner.infer(env.observe(), args.eval_mode)
                    _, _, _, done, info, success = env.step(latent)
                    for row in info:
                        i = row['env']
                        if env.course and counts[i] >= args.eval_attempts:
                            continue
                        counts[i] += 1
                        episodes.append(dict(row, action_mode=args.eval_mode, end_step=step))
                    if env.course and min(counts) >= args.eval_attempts:
                        break
                    env.finish_episodes(done, success)
            missing = [args.eval_attempts - n for n in counts] if env.course else []
            (args.output / 'evaluation.json').write_text(json.dumps(episodes, indent=2))
            (args.output / 'evaluation_summary.json').write_text(json.dumps(dict(
                per_terrain=terrain_statistics(episodes), steps=step, action_mode=args.eval_mode,
                per_terrain_level=terrain_statistics(episodes, ('terrain', 'level')),
                per_level_course=terrain_statistics(episodes, ('level', 'course')) if env.course else {},
                requested_attempts=config.num_envs * args.eval_attempts if env.course else None,
                completed=len(episodes), missing_attempts=sum(missing), complete=not any(missing),
                unfinished_episode_steps=[int(env.steps[i]) if not env.course or missing[i] else 0
                                          for i in range(config.num_envs)]), indent=2))
        else:
            runner.train(args.iterations, args.save_interval)
        for key, value in decoder.state_dict().items():
            if not torch.equal(value.cpu(), ae_checkpoint['model'][key].cpu()):
                raise RuntimeError(f'Frozen AE was modified: {key}')
        if runner.flow is not None:
            for key, value in runner.flow.state_dict().items():
                if not torch.equal(value.cpu(), runner.flow_artifact['model'][key].cpu()):
                    raise RuntimeError(f'Frozen Flow changed: {key}')
        print('PLANNER_OK', args.output, flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        # Kit teardown can hang after partially initialized physics/managers.
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        if env is not None:
            env.close()
        if 'torch' in locals() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        launcher.app.close()


if __name__ == '__main__':
    main()
