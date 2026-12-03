"""Independent Climb command sweep on a varied-height platform course."""
import argparse
import random
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--seconds', type=float, default=45)
parser.add_argument('--cycles', type=int, default=0, help='0 repeats until the window closes')
parser.add_argument('--ae', type=Path)
parser.add_argument('--record-latents', type=Path)
parser.add_argument('--small-scene-buffers', action='store_true')
parser.add_argument('--platform-seed', type=int, default=20261203)
parser.add_argument('--platform-count', type=int, default=7)
parser.add_argument('--min-platform-height', type=float, default=0.10)
parser.add_argument('--max-platform-height', type=float, default=0.90)
parser.add_argument('--train-max-platform-height', type=float, default=0.80)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.seconds <= 0 or args.cycles < 0 or not args.checkpoint.is_file():
    parser.error('Provide an existing checkpoint, positive seconds and nonnegative cycles')
if args.record_latents and not args.ae:
    parser.error('--record-latents requires --ae')
if not 2 <= args.platform_count <= 7:
    parser.error('--platform-count must be between 2 and 7')
if not 0.0 < args.min_platform_height < args.max_platform_height:
    parser.error('platform heights must be positive and min < max')
if not args.min_platform_height <= args.train_max_platform_height <= args.max_platform_height:
    parser.error('--train-max-platform-height must lie inside the playback height range')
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
    cfg.commands.base_velocity.debug_vis = not args.headless
    # Stratified random samples cover low, medium and high platforms on every run.
    # Keep the requested maximum as an explicit high-platform stress case.
    rng = random.Random(args.platform_seed)
    span = args.max_platform_height - args.min_platform_height
    heights = [
        rng.uniform(
            args.min_platform_height + span * index / args.platform_count,
            args.min_platform_height + span * (index + 1) / args.platform_count,
        )
        for index in range(args.platform_count - 1)
    ]
    heights.append(args.max_platform_height)
    rng.shuffle(heights)
    heights = tuple(round(height, 3) for height in heights)
    sequence_cfg = cfg.scene.terrain.terrain_generator.sub_terrains['high_platform_sequence']
    sequence_cfg.platform_heights = heights
    print(
        f'CLIMB_PLATFORMS seed={args.platform_seed} '
        f'heights_m={[round(height, 3) for height in heights]} '
        f'train_max_m={args.train_max_platform_height:.3f}',
        flush=True,
    )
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
        import asyncio
        import omni.ui as ui
        import omni.kit.app
        history_size = 300
        histories = {
            name: deque([0.0] * history_size, maxlen=history_size)
            for name in ('cmd_vx', 'actual_vx', 'actual_vy', 'cmd_yaw', 'actual_yaw')
        }
        window = ui.Window(
            'Climb Random Platform Sweep',
            width=680,
            height=520,
            dockPreference=ui.DockPreference.RIGHT_TOP,
        )
        with window.frame:
            with ui.VStack(spacing=8):
                title = ui.Label('', height=45, word_wrap=True)
                status = ui.Label('', height=35, word_wrap=True)
                height_labels = [
                    f'{height:.2f}{"*" if height > args.train_max_platform_height else ""}' for height in heights
                ]
                ui.Label(
                    f'Platform heights (m): {", ".join(height_labels)}\n'
                    f'* above the {args.train_max_platform_height:.2f} m training maximum',
                    height=45,
                    word_wrap=True,
                )
                ui.Label(
                    'Linear velocity: green=target vx, blue=actual vx, orange=actual vy   (m/s)', height=20
                )
                with ui.ZStack(height=150):
                    ui.Rectangle(
                        style={'background_color': 0xFF181818, 'border_color': 0xFF777777, 'border_width': 1}
                    )
                    plot_cmd_vx = ui.Plot(
                        ui.Type.LINE, -2.5, 2.5, *histories['cmd_vx'],
                        height=150, style={'color': 0xFF00FF00, 'background_color': 0x0},
                    )
                    plot_actual_vx = ui.Plot(
                        ui.Type.LINE, -2.5, 2.5, *histories['actual_vx'],
                        height=150, style={'color': 0xFFFF6600, 'background_color': 0x0},
                    )
                    plot_actual_vy = ui.Plot(
                        ui.Type.LINE, -2.5, 2.5, *histories['actual_vy'],
                        height=150, style={'color': 0xFF0088FF, 'background_color': 0x0},
                    )
                ui.Label('Yaw rate: yellow=target, red=actual   (rad/s)', height=20)
                with ui.ZStack(height=120):
                    ui.Rectangle(
                        style={'background_color': 0xFF181818, 'border_color': 0xFF777777, 'border_width': 1}
                    )
                    plot_cmd_yaw = ui.Plot(
                        ui.Type.LINE, -3.5, 3.5, *histories['cmd_yaw'],
                        height=120, style={'color': 0xFF00FFFF, 'background_color': 0x0},
                    )
                    plot_actual_yaw = ui.Plot(
                        ui.Type.LINE, -3.5, 3.5, *histories['actual_yaw'],
                        height=120, style={'color': 0xFF4444FF, 'background_color': 0x0},
                    )
                ui.Label(
                    'Scene arrows: green=target horizontal velocity, blue=actual horizontal velocity.', height=20
                )
        async def dock_data_panel_right():
            # Docking during construction is ignored by Kit on some saved layouts.
            # Wait until both windows have entered the workspace, then dock explicitly.
            for _ in range(10):
                await omni.kit.app.get_app().next_update_async()
                viewport_window = ui.Workspace.get_window('Viewport')
                data_window = ui.Workspace.get_window('Climb Random Platform Sweep')
                if viewport_window is not None and data_window is not None:
                    data_window.dock_in(viewport_window, ui.DockPosition.RIGHT, 0.30)
                    await omni.kit.app.get_app().next_update_async()
                    print('CLIMB_UI_DOCKED_RIGHT', flush=True)
                    return
            print('CLIMB_UI_DOCK_FAILED', flush=True)

        dock_task = asyncio.ensure_future(dock_data_panel_right())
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
                status.text = (
                    f'ACT vx/vy/yaw={v[0].item():+.2f}/{v[1].item():+.2f}/{w.item():+.2f}   '
                    f'elapsed={step % steps_per_case * env.unwrapped.step_dt:.1f}/{args.seconds:.0f}s   '
                    f'terminations={terminations}'
                )
                values = {
                    'cmd_vx': term.command[0, 0].item(),
                    'actual_vx': v[0].item(),
                    'actual_vy': v[1].item(),
                    'cmd_yaw': term.command[0, 2].item(),
                    'actual_yaw': w.item(),
                }
                for name, value in values.items():
                    histories[name].append(value)
                plot_cmd_vx.set_data(*histories['cmd_vx'])
                plot_actual_vx.set_data(*histories['actual_vx'])
                plot_actual_vy.set_data(*histories['actual_vy'])
                plot_cmd_yaw.set_data(*histories['cmd_yaw'])
                plot_actual_yaw.set_data(*histories['actual_yaw'])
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
