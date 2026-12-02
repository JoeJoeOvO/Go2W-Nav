"""Headless or interactive inference using a checkpoint produced by this project."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from isaaclab.app import AppLauncher
from go2w_nav.terrain_free_loco.tasks import TASKS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument(
    "--jump-generalization",
    action="store_true",
    help="Continuously sample expanded Jump targets and speeds during interactive playback.",
)
parser.add_argument(
    "--jump-line-distance",
    type=float,
    help="Use one fixed forward target distance measured from the yellow Jump trigger line.",
)
parser.add_argument("--jump-target-y", type=float, default=0.0)
parser.add_argument("--jump-target-height", type=float, default=0.2)
parser.add_argument("--jump-speed", type=float, default=1.0)
parser.add_argument(
    "--jump-sweep",
    action="store_true",
    help="Cycle through a 3x3x3 grid of Jump distance, lateral offset, and height commands.",
)
parser.add_argument('--ae', type=Path)
parser.add_argument('--record-latents', type=Path)
parser.add_argument('--realtime', action='store_true')
parser.add_argument('--sweep-cycles', type=int, default=0)
parser.add_argument('--small-scene-buffers', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint.is_file():
    parser.error("Checkpoint does not exist")
launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import torch
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper

    cfg, agent = configs(args.task, play=True)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    if args.jump_generalization or args.jump_line_distance is not None or args.jump_sweep:
        if args.task != "Go2W-Nav-Jump-v0":
            raise ValueError("Jump target options are only valid for Go2W-Nav-Jump-v0")
        cfg.commands.parkour.forward_speed_range = (0.1, 2.0)
        cfg.commands.parkour.speed_endpoint_probability = 0.0
        cfg.commands.parkour.continuous_target_x_range = (0.3, 1.0)
        cfg.commands.parkour.continuous_target_y_range = (-0.25, 0.25)
        cfg.commands.parkour.continuous_target_height_range = (0.1, 0.3)
    if args.jump_sweep:
        if args.jump_line_distance is not None:
            raise ValueError("Use either --jump-sweep or --jump-line-distance, not both")
        line_x = cfg.commands.parkour.front_leg_takeoff_line_x
        cfg.commands.parkour.command_schedule = tuple(
            (height, line_x + distance, lateral, 1.0)
            for height in (0.1, 0.2, 0.3)
            for lateral in (-0.25, 0.0, 0.25)
            for distance in (0.3, 0.65, 1.0)
        )
        cfg.commands.parkour.collect_evaluation_records = True
    if args.jump_line_distance is not None:
        if args.jump_line_distance <= 0:
            raise ValueError("--jump-line-distance must be positive")
        target_x = cfg.commands.parkour.front_leg_takeoff_line_x + args.jump_line_distance
        cfg.commands.parkour.forward_speed_range = (args.jump_speed, args.jump_speed)
        cfg.commands.parkour.continuous_target_x_range = (target_x, target_x)
        cfg.commands.parkour.continuous_target_y_range = (args.jump_target_y, args.jump_target_y)
        cfg.commands.parkour.continuous_target_height_range = (
            args.jump_target_height,
            args.jump_target_height,
        )
    if args.small_scene_buffers:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import configure_small_scene
        configure_small_scene(cfg)
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if state["task"] != args.task:
        raise ValueError("Checkpoint task does not match --task")
    obs = env.get_observations()
    policy_cfg = dict(state["cfg"]["policy"])
    policy_cfg.pop("class_name")
    policy = ActorCritic(obs, state["cfg"]["obs_groups"], env.num_actions, **policy_cfg).to(args.device)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    policy.eval()
    adapter = None
    if args.ae:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import LatentRecorder
        adapter = LatentRecorder(args.ae,args.checkpoint,args.task.split('-')[2].lower(),args.device,args.record_latents)
        if not args.headless:
            import omni.ui as ui
            ae_window=ui.Window('Skill + AE live control',width=600,height=150)
            with ae_window.frame:
                with ui.VStack():
                    ui.Label('Live observation -> frozen Skill -> action -> Encoder -> z(16) -> Decoder -> robot',word_wrap=True)
                    ae_status=ui.Label('Starting...',word_wrap=True)
    elif args.record_latents:
        raise ValueError('--record-latents requires --ae')
    sweep_results=[]
    sweep_term = None
    sweep_case = 1
    sweep_window = None
    sweep_command_label = None
    sweep_result_label = None
    if args.jump_sweep:
        sweep_term = env.unwrapped.command_manager.get_term("parkour")
        if not args.headless:
            import omni.ui as ui
            sweep_window = ui.Window(
                "Jump Sweep Live Results",
                width=560,
                height=300,
                visible=True,
                dock_preference=ui.DockPreference.RIGHT_TOP,
            )
            with sweep_window.frame:
                with ui.VStack(spacing=8):
                    ui.Label("CURRENT COMMAND", style={"font_size": 20, "color": 0xFF55DDFF})
                    sweep_command_label = ui.Label("Waiting...", height=70, word_wrap=True, style={"font_size": 18})
                    ui.Separator(height=4)
                    ui.Label("PREVIOUS RESULT", style={"font_size": 20, "color": 0xFF55DDFF})
                    sweep_result_label = ui.Label(
                        "No completed case yet.",
                        height=150,
                        word_wrap=True,
                        style={"font_size": 17},
                    )

        def print_sweep_command(case):
            target = sweep_term.target_descriptor[0]
            distance = target[1].item() - sweep_term.cfg.front_leg_takeoff_line_x
            command_text = (
                f"Case {case:02d}/27\n"
                f"distance={distance:.3f} y={target[2].item():+.3f} "
                f"height={target[0].item():.3f} speed={sweep_term.forward_speed[0].item():.3f}"
            )
            if sweep_command_label is not None:sweep_command_label.text = command_text
            print("SWEEP_CMD " + command_text.replace("\n", " "), flush=True)

        print_sweep_command(sweep_case)
    with torch.inference_mode():
        for step in range(args.steps):
            if not launcher.app.is_running():break
            tick=time.monotonic()
            action=policy.act_inference(obs)
            term=env.unwrapped.command_manager.get_term('parkour' if args.task=='Go2W-Nav-Jump-v0' else 'base_velocity')
            phase=0
            if args.task=='Go2W-Nav-Jump-v0':
                phase=term.active.long()+((term.active & term.air_seen & ~term.touchdown_seen).long())
                phase[term.touchdown_seen]=3
                phase[term.locomotion_only]=4
            if adapter:
                action=adapter(action,term.command,sweep_case-1 if sweep_term is not None else 0,phase)
                if not args.headless and step%10==0:
                    ae_status.text=f'{args.task}  step={step}  |z|={adapter.last_norm:.3f}  action RMSE={adapter.last_error:.5f}\nCommand: {term.command[0].tolist()}'
            obs, _, _, _ = env.step(action)
            if sweep_term is not None and sweep_term.completed_evaluations:
                for batch in sweep_term.completed_evaluations:
                    for index in range(len(batch["speed"])):
                        target = batch["target"][index]
                        touchdown = batch["touchdown_position"][index]
                        line_x = sweep_term.cfg.front_leg_takeoff_line_x
                        cmd_distance = target[1].item() - line_x
                        actual_distance = touchdown[0].item() - line_x
                        result_text = (
                            f"Case {sweep_case:02d}/27\n"
                            f"cmd(distance={cmd_distance:.3f},y={target[2].item():+.3f},"
                            f"height={target[0].item():.3f},speed={batch['speed'][index].item():.3f})\n"
                            f"actual(distance={actual_distance:.3f},y={touchdown[1].item():+.3f},"
                            f"height={batch['peak_height'][index].item():.3f},"
                            f"speed={batch['trigger_speed'][index].item():.3f})\n"
                            f"error(dx={touchdown[0].item() - target[1].item():+.3f},"
                            f"dy={touchdown[1].item() - target[2].item():+.3f},"
                            f"dh={batch['peak_height'][index].item() - target[0].item():+.3f},"
                            f"dv={batch['trigger_speed'][index].item() - batch['speed'][index].item():+.3f})\n"
                            f"takeoff={int(batch['takeoff'][index])} "
                            f"touchdown={int(batch['touchdown'][index])} "
                            f"success={int(batch['success'][index])}"
                        )
                        sweep_results.append({key:batch[key][index].tolist() for key in batch})
                        if sweep_result_label is not None:sweep_result_label.text = result_text
                        print("SWEEP_RESULT " + result_text.replace("\n", " "), flush=True)
                        sweep_case = sweep_case % 27 + 1
                sweep_term.completed_evaluations.clear()
                print_sweep_command(sweep_case)
            if args.realtime:time.sleep(max(0,env.unwrapped.step_dt-(time.monotonic()-tick)))
            if args.sweep_cycles and len(sweep_results)>=27*args.sweep_cycles:break
    if adapter:
        adapter.save(complete=(len(sweep_results)>=27*args.sweep_cycles if args.sweep_cycles else step+1>=args.steps),
                     jump_results=sweep_results,requested_steps=args.steps)
    print(f"PLAY_OK task={args.task} steps={args.steps}", flush=True)
    env.close()
except Exception:
    import traceback

    traceback.print_exc()
    print("RUN_FAILED", file=sys.stderr, flush=True)
    # Isaac fast shutdown may otherwise hide the Python exception's exit code.
    # A nonzero worker exit lets torchrun stop its peers instead of waiting forever.
    import os

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    launcher.app.close()
