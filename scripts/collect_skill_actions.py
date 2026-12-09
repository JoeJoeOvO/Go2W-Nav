"""Collect deterministic SOTA skill actions, without changing expert weights."""
import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--skill', choices=['gait', 'climb', 'jump'], required=True)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--num-envs', type=int, default=64)
parser.add_argument('--steps', type=int, default=4000)
parser.add_argument('--shard-steps', type=int, default=250)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--trajectories', type=int, default=0, help='Quota of successful trajectories; 0 uses legacy step collection')
parser.add_argument('--redistribute-stalled', action='store_true', help='Report stalled strata and redistribute remaining quota after substantial attempts')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 4 or args.steps < 1 or args.shard_steps < 1 or args.trajectories < 0:
    parser.error('Need >=4 environments and positive steps/shard-steps')
if not args.checkpoint.is_file() or args.output.exists():
    parser.error('Need existing checkpoint and a new output directory')
launcher = AppLauncher(args)
try:
    from go2w_nav.terrain_free_loco.datasets.collection import collect
    collect(args)
except Exception:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
finally:
    launcher.app.close()
