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
parser.add_argument('--num-envs', type=int, default=None)
parser.add_argument('--steps', type=int, default=None)
parser.add_argument('--shard-steps', type=int, default=250)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--cell-worker-index', type=int, default=0)
parser.add_argument('--cell-worker-count', type=int, default=1)
parser.add_argument('--initial-manifest', type=Path, help='Audited whole-trajectory data credited to frame/pair quotas')
parser.add_argument('--target-frames', type=int, default=0, help='Accepted frame target, balanced across command cells; preserves whole trajectories')
parser.add_argument('--trajectories', type=int, default=0, help='Quota of successful trajectories; 0 uses legacy step collection')
parser.add_argument('--redistribute-stalled', action='store_true', help='Report stalled strata and redistribute remaining quota after substantial attempts')
parser.add_argument('--trajectory-preview', action='store_true', help='Single robot GUI running the actual successful-trajectory collector')
parser.add_argument('--gait-approach', action='store_true', help='Gait before takeover line, specialist after; successful trajectory collection only')
parser.add_argument('--gait-checkpoint', type=Path, default=Path(__file__).resolve().parents[1]/'outputs/sota_model/gait/model_005000.pt')
parser.add_argument('--gait-grid', action='store_true', help='Interval-grid gait collection; defaults to 8096 environments')
parser.add_argument('--grid-target-frames', type=int, default=0, help='Shared accepted-frame target; 0 uses step budget')
parser.add_argument('--grid-preview', action='store_true', help='Single robot GUI preview using the real grid collector')
parser.add_argument('--coverage-db', type=Path, help='Shared local SQLite ledger across GPU worker processes')
parser.add_argument('--worker-id', default='worker0')
parser.add_argument('--grid-linear-tolerance', type=float, default=0.5)
parser.add_argument('--grid-yaw-tolerance', type=float, default=0.35)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.trajectory_preview:
    if args.headless or not args.trajectories or args.gait_grid:
        parser.error('--trajectory-preview requires GUI, --trajectories and no --gait-grid')
    args.num_envs=1
if args.grid_preview:
    if not args.gait_grid or args.headless: parser.error('--grid-preview requires --gait-grid and GUI')
    args.num_envs=1
if args.num_envs is None: args.num_envs = 8096 if args.gait_grid else 64
if args.gait_grid and (args.skill != 'gait' or args.trajectories): parser.error('--gait-grid requires gait and no --trajectories')
if args.steps is None: args.steps = 3000 if args.gait_grid else 4000
if args.grid_target_frames < 0: parser.error('Target frames must be nonnegative')
if args.grid_linear_tolerance <= 0 or args.grid_yaw_tolerance <= 0: parser.error('Tracking tolerances must be positive')
if not args.worker_id.replace('_','').replace('-','').isalnum(): parser.error('worker-id must be alphanumeric with _ or -')
if args.coverage_db and not args.coverage_db.parent.is_dir(): parser.error('coverage-db parent must exist')
if (args.num_envs < 4 and not (args.grid_preview or args.trajectory_preview)) or args.steps < 1 or args.shard_steps < 1 or args.trajectories < 0:
    parser.error('Need >=4 environments and positive steps/shard-steps')
if not args.checkpoint.is_file() or args.output.exists():
    parser.error('Need existing checkpoint and a new output directory')
if args.gait_approach and (args.skill not in ('jump','climb') or not args.trajectories or not args.gait_checkpoint.is_file()):
    parser.error('--gait-approach requires jump/climb, --trajectories and an existing gait checkpoint')
if not 0 <= args.cell_worker_index < args.cell_worker_count:
    parser.error('Invalid cell worker index/count')
if args.cell_worker_count > 1 and not args.target_frames:
    parser.error('Cell partition requires --target-frames')
if args.target_frames < 0 or (args.target_frames and (not args.trajectories or args.redistribute_stalled or not args.gait_approach)):
    parser.error('--target-frames requires positive --trajectories and no redistribution')
if args.initial_manifest and (not args.target_frames or not args.initial_manifest.is_file() or not args.gait_approach):
    parser.error('--initial-manifest requires target frames, gait approach and an existing audited manifest')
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
