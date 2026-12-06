"""Train one independent skill; --num-envs is per GPU, --updates is additional updates."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from isaaclab.app import AppLauncher
from go2w_nav.terrain_free_loco.tasks import TASKS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--num-envs", type=int, default=None)
parser.add_argument("--updates", type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True, help="New run directory; never silently overwrite a run")
parser.add_argument("--distributed", action="store_true")
loading = parser.add_mutually_exclusive_group()
loading.add_argument("--checkpoint", type=Path, help="Resume the same task with optimizer state")
loading.add_argument("--pretrain-checkpoint", type=Path, help="Climb only: initialize from your Rough pretraining")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
world = int(os.environ.get("WORLD_SIZE", 1))
rank = int(os.environ.get("RANK", 0))
if args.distributed != (world > 1):
    parser.error("Use --distributed with torchrun and at least two GPUs")
if args.num_envs is not None and args.num_envs < 1:
    parser.error("--num-envs must be positive")
if args.updates is not None and args.updates < 1:
    parser.error("--updates must be positive")
if args.pretrain_checkpoint and args.task != "Go2W-Nav-Climb-v0":
    parser.error("--pretrain-checkpoint is only for Climb")
if args.task == "Go2W-Nav-Climb-v0" and not (args.pretrain_checkpoint or args.checkpoint):
    parser.error("Climb requires --pretrain-checkpoint, or --checkpoint to resume Climb")
for path in (args.checkpoint, args.pretrain_checkpoint):
    if path and not path.is_file():
        parser.error(f"Checkpoint does not exist: {path}")
# Each rank checks the same preexisting file set; setup/outputs happen after process-group rendezvous.

if world > 1:
    args.device = f'cuda:{int(os.environ["LOCAL_RANK"])}'
launcher = AppLauncher(args)
app = launcher.app
try:
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.common.rl.runner import SkillRunner
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper

    if world > 1:
        from datetime import timedelta

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=15))
    valid_output = not args.output.exists() or not any(args.output.iterdir())
    if world > 1:
        valid = torch.tensor(int(valid_output), device=args.device)
        torch.distributed.all_reduce(valid, op=torch.distributed.ReduceOp.MIN)
        valid_output = bool(valid.item())
    if not valid_output:
        raise ValueError("Output must be a new or empty directory")
    env_cfg, agent_cfg = configs(args.task)
    env_cfg.seed = agent_cfg.seed = args.seed + rank
    env_cfg.sim.device = agent_cfg.device = args.device
    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if getattr(args, "headless", False) and hasattr(env_cfg, "commands"):
        for command in vars(env_cfg.commands).values():
            if hasattr(command, "debug_vis"):
                command.debug_vis = False
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = SkillRunner(env, agent_cfg.to_dict(), args.output, args.task)
    if args.checkpoint:
        runner.load(args.checkpoint)
    if args.pretrain_checkpoint:
        runner.load(args.pretrain_checkpoint, pretrain=True)
    if rank == 0:
        dump_yaml(str(args.output / "env.yaml"), env_cfg)
        dump_yaml(str(args.output / "agent.yaml"), agent_cfg)
        (args.output / "run.json").write_text(
            json.dumps(
                {
                    **vars(args),
                    "world_size": world,
                    "environments_per_gpu": env.num_envs,
                    "total_environments": env.num_envs * world,
                    "python": sys.version,
                    "torch": torch.__version__,
                },
                default=str,
                indent=2,
            )
        )
    runner.learn(args.updates if args.updates is not None else agent_cfg.max_iterations)
    print(f"TRAIN_OK task={args.task} completed_updates={runner.updates}", flush=True)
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
    if "torch" in locals() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    app.close()
