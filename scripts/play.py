"""Headless or interactive inference using a checkpoint produced by this project."""

import argparse
import sys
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
    with torch.inference_mode():
        for _ in range(args.steps):
            obs, _, _, _ = env.step(policy.act_inference(obs))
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
