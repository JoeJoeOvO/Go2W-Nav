"""Deterministic latent Planner playback with visible navigation goals."""
import argparse
import json
import time
from pathlib import Path


def main():
    from isaaclab.app import AppLauncher
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--navigation-version', type=int, choices=(1, 2), help='Explicit environment override for diagnostic replay')
    p.add_argument('--level', type=int, default=0)
    p.add_argument('--seed', type=int, default=1042)
    p.add_argument('--focus', type=int, default=0, choices=range(9))
    p.add_argument('--tour', action='store_true', help='Switch terrain camera every 10 seconds')
    p.add_argument('--steps', type=int, default=0, help='0: run until window closes')
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    if args.headless and args.steps == 0:
        p.error('Headless playback requires a finite --steps')
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args)
    env = None
    try:
        import torch
        import numpy as np
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        from .environment import NavigationEnv
        from .config import PlannerConfig
        from .ppo import PlannerPPO
        from .terrains.nine_terrain import NINE_FAMILIES
        from .goals import GOAL_TYPES
        from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder
        torch.set_num_threads(4)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        settings = checkpoint['config'].copy()
        settings.setdefault('navigation_version', 1)
        if args.navigation_version is not None:
            settings['navigation_version'] = args.navigation_version
        settings.update(num_envs=9, total_envs=9, world_size=1, rank=0, env_offset=0,
                        seed=args.seed, initial_level=args.level, curriculum=False)
        cfg = PlannerConfig(**settings)
        ae = checkpoint['autoencoder']
        state = ae['model']
        decoder = ActionAutoencoder(state['mean'], state['scale'], ae['latent_dim']).to(args.device)
        decoder.load_state_dict(state)
        decoder.eval().requires_grad_(False)
        env = NavigationEnv(cfg, decoder, ae, args.device)
        runner = PlannerPPO(env, args.output, ae, checkpoint['ae_sha256'])
        runner.policy.load_state_dict(checkpoint['policy'])
        runner.policy.eval()
        # Visual-only geometry: no collider and no inclusion in the terrain raycast mesh.
        goal_marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/PlannerGoal', markers={
            'goal': sim_utils.SphereCfg(radius=.16, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.,1.,.1)))}))
        label = None
        if not args.headless:
            import omni.ui as ui
            window = ui.Window('Planner playback', width=680, height=320)
            with window.frame:
                label = ui.Label('', word_wrap=True)
        meta = dict(checkpoint=str(args.checkpoint.resolve()), iteration=checkpoint['iteration'],
                    samples=checkpoint['samples'], level=args.level, seed=args.seed,
                    navigation_version=cfg.navigation_version, ae_sha256=checkpoint['ae_sha256'], actuator_types={k:type(v).__name__ for k,v in env.robot.actuators.items()},
                    goal_marker='green sphere: base-height target')
        (args.output/'playback.json').write_text(json.dumps(meta,indent=2))
        step = 0
        goal_numbers = [1] * 9
        reset_counts = [0] * 9
        last_events = ['Initial safe spawn'] * 9
        with (args.output/'episodes.jsonl').open('a') as episodes, torch.no_grad():
            while app.app.is_running() and (args.steps == 0 or step < args.steps):
                tick = time.monotonic()
                dist, _ = runner.prediction(env.observe())
                _, _, _, done, info, success = env.step(dist.mean.tanh())
                for row in info:
                    episodes.write(json.dumps(row)+'\n')
                    i = row['env']
                    reason = 'SUCCESS' if row['success'] else ('FAILURE' if row['failure'] else 'TIMEOUT')
                    reset = bool(done[i])
                    action = 'RESET TO SPAWN' if reset else 'NEXT GOAL (NO RESET)'
                    last_events[i] = f'{reason}: {action} at {step*env.dt:.1f}s'
                    goal_numbers[i] += 1
                    reset_counts[i] += int(reset)
                    print(f'NAV_EVENT env={i} {last_events[i]}', flush=True)
                if info:
                    episodes.flush()
                env.finish_episodes(done, success)
                goal_marker.visualize(translations=env.goal)
                index = (args.focus + step // 500) % 9 if args.tour else args.focus
                if step % 5 == 0:
                    pos = env.robot.data.root_pos_w[index].cpu().numpy()
                    goal = env.goal[index].cpu().numpy()
                    center = (pos+goal)*.5
                    span = max(6.,float(np.linalg.norm(goal[:2]-pos[:2])))
                    env.env.sim.set_camera_view((center+np.array([span*.45,-span*.8,span*.65])).tolist(),center.tolist())
                    if label:
                        target = (f'{NINE_FAMILIES[int(env.goal_tile[index])%9]} / level {int(env.goal_tile[index])//9} / '
                                  f'{GOAL_TYPES[int(env.goal_kind[index])]}' if cfg.navigation_version == 2 else 'legacy target')
                        label.text = (f'Policy {checkpoint["iteration"]} | Task v{cfg.navigation_version} | Spawn: {NINE_FAMILIES[index]} L{args.level}\n'
                                      f'Goal #{goal_numbers[index]}: {target}\n'
                                      f'XYZ: {goal[0]:.2f}, {goal[1]:.2f}, {goal[2]:.2f} | 3D distance: {np.linalg.norm(goal-pos):.2f} m\n'
                                      f'Goal timer: {int(env.segment_steps[index])*env.dt:.1f}/{cfg.goal_timeout_seconds:.0f}s | '
                                      f'Episode: {int(env.steps[index])*env.dt:.1f}/{cfg.continuous_episode_seconds:.0f}s\n'
                                      f'Resets: {reset_counts[index]} | {last_events[index]}\n'
                                      'Green sphere: body-height target.\n'
                                      'Old policy in new task: inspect transitions, not policy quality.')
                step += 1
                if not args.headless:
                    time.sleep(max(0.,env.dt-(time.monotonic()-tick)))
        (args.output/'completed.json').write_text(json.dumps({'steps':step,'goals':env.goal.cpu().tolist()}))
        print('PLAY_PLANNER_OK',step,flush=True)
    except Exception:
        import traceback, os, sys
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    finally:
        if env is not None:
            env.close()
        app.app.close()


if __name__ == '__main__':
    main()
