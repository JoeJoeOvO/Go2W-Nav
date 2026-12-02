"""Independent Climb command sweep on the six-platform playback course."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--seconds', type=float, default=30)
parser.add_argument('--cycles', type=int, default=0, help='0 repeats until the window closes')
parser.add_argument('--ae', type=Path)
parser.add_argument('--record-latents', type=Path)
parser.add_argument('--small-scene-buffers', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.seconds <= 0 or args.cycles < 0 or not args.checkpoint.is_file():
    parser.error('Provide an existing checkpoint, positive seconds and nonnegative cycles')
if args.record_latents and not args.ae:
    parser.error('--record-latents requires --ae')
launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import torch
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper

    task = 'Go2W-Nav-Climb-v0'
    cfg, agent = configs(task, play=True)
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.episode_length_s = args.seconds
    if args.small_scene_buffers:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import configure_small_scene
        configure_small_scene(cfg)
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if state['task'] != task:
        raise ValueError('Expected a Climb checkpoint')
    obs = env.get_observations()
    params = dict(state['cfg']['policy'])
    params.pop('class_name')
    policy = ActorCritic(obs, state['cfg']['obs_groups'], env.num_actions, **params).to(args.device)
    policy.load_state_dict(state['model_state_dict'], strict=True)
    policy.eval()
    term = env.unwrapped.command_manager.get_term('base_velocity')
    speeds = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    adapter = None
    if args.ae:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import LatentRecorder
        adapter = LatentRecorder(args.ae, args.checkpoint, 'climb', args.device, args.record_latents)
    if not args.headless:
        import omni.ui as ui
        window = ui.Window('Climb Command Sweep', width=590, height=220)
        with window.frame:
            with ui.VStack(spacing=10):
                title = ui.Label('', height=60, word_wrap=True)
                actual = ui.Label('', height=100, word_wrap=True)
                ui.Label('Forward speed sweep; world heading target remains zero.', word_wrap=True)
    steps_per_case = max(1, round(args.seconds / env.unwrapped.step_dt))
    step, case, terminations = 0, -1, 0
    with torch.inference_mode():
        while launcher.app.is_running() and (args.cycles == 0 or step < args.cycles * len(speeds) * steps_per_case):
            tick = time.monotonic()
            index = (step // steps_per_case) % len(speeds)
            if index != case:
                case = index
                # Fix the sampling range too, so automatic episode resets keep this case.
                term.cfg.ranges.lin_vel_x = (speeds[case], speeds[case])
                term.cfg.ranges.lin_vel_y = (0.0, 0.0)
                term.cfg.ranges.heading = (0.0, 0.0)
                env.reset()
                print('CLIMB_CMD', case + 1, 'vx', speeds[case], 'heading', 0.0, flush=True)
            term.time_left[:] = float('inf')
            term.is_standing_env[:] = False
            term.is_heading_env[:] = True
            term.heading_target[:] = 0.0
            term.command[:, 0] = speeds[case]
            term.command[:, 1] = 0.0
            # Preserve the training heading controller rather than forcing zero yaw rate.
            term._update_command()
            obs = env.get_observations()
            action = policy.act_inference(obs)
            if adapter:
                action = adapter(action, term.command, case)
            obs, _, done, _ = env.step(action)
            terminations += int(done.sum().item())
            if not args.headless and step % 10 == 0:
                robot = env.unwrapped.scene['robot']
                v = robot.data.root_lin_vel_b[0]
                w = robot.data.root_ang_vel_b[0, 2]
                title.text = f'{case + 1}/{len(speeds)} CMD vx={speeds[case]:.2f}, vy=0, heading=0\nYaw-rate feedback={term.command[0, 2].item():+.2f}'
                actual.text = f'ACT vx/vy/yaw={v[0].item():+.2f}/{v[1].item():+.2f}/{w.item():+.2f}\nEpisode terminations: {terminations}'
            step += 1
            if not args.headless:
                time.sleep(max(0, env.unwrapped.step_dt - (time.monotonic() - tick)))
    if adapter:
        adapter.save(complete=args.cycles > 0 and step >= args.cycles * len(speeds) * steps_per_case,
                     speeds=list(speeds), heading=0.0, terminations=terminations)
    print(f'CLIMB_SWEEP_OK steps={step} cases={len(speeds)} terminations={terminations}', flush=True)
    env.close()
except Exception:
    import traceback, os
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    launcher.app.close()
