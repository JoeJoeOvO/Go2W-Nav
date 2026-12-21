"""Train a single-terrain or shared 16-terrain Planner, or evaluate one terrain."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from go2w_nav.planner.config import (
    ARCHIVE_VERSION,
    DT,
    SUBSTEPS,
    TERRAINS,
    VALID_SKILL_SETS,
    CourseConfig,
    PlannerConfig,
    planner_version,
    resolve_run,
)

from .config import DEFAULTS, apply_ppo


def main(play=False):
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, help="Fresh run PlannerConfig YAML or JSON with optional reward overrides")
    p.add_argument("--terrain", choices=TERRAINS)
    p.add_argument("--mixed16", action="store_true")
    p.add_argument("--eval-family", choices=TERRAINS)
    p.add_argument("--resume", "--checkpoint", type=Path)
    p.add_argument("--num-envs", type=int, help="Per GPU")
    p.add_argument("--microbatch-size", type=int, help="Per-GPU forward/backward chunk size within one PPO minibatch")
    p.add_argument("--seed", "--eval-seed", type=int)
    p.add_argument("--iterations", type=int, default=1000, help="Additional iterations")
    p.add_argument("--save-interval", type=int, default=100)
    p.add_argument("--distributed", action="store_true")
    p.add_argument("--cpu-occ", action="store_true")
    p.add_argument(
        "--amp-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA bfloat16 autocast for BEV encoding and PPO updates (FP32 loss)",
    )
    p.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile Mid360BevEncoder in-place on CUDA for faster training",
    )
    p.add_argument("--pointcloud-dr", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--vision-delay", nargs=2, type=int, metavar=("MIN", "MAX"))
    p.add_argument("--skill-set", choices=VALID_SKILL_SETS, help="Frozen skill library ('default' 3-skill or 'gait3' 4-skill)")
    p.add_argument("--categorical-gait", action="store_true")
    p.add_argument("--disable-jump", action="store_true", help="Mask out Jump skill (allow only Gait and Climb)")
    p.add_argument("--disable-climb", action="store_true", help="Mask out Climb skill")
    p.add_argument("--no-scan-delta", action="store_true")
    p.add_argument("--level", "--eval-level", type=int, choices=range(6))
    p.add_argument("--nav-level", type=int, choices=range(6), help="Set navigation sampling and radius for evaluation")
    p.add_argument("--evaluate", action="store_true", default=play)
    p.add_argument("--eval-mode", "--mode", choices=("mean", "sample"), default="mean")
    p.add_argument("--eval-split", "--split", choices=("train", "validation", "test"), default="validation")
    p.add_argument("--eval-steps", "--steps", type=int, default=1500)
    p.add_argument("--eval-attempts", type=int, default=1)
    p.add_argument("--video", action="store_true")
    p.add_argument(
        "--calibrate", choices=("rolling", "trot", "bound", "climb"), help="Fixed execution probe only"
    )
    defaults = DEFAULTS
    for name, value in defaults.items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value))
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.play = play
    args.evaluate |= bool(args.calibrate)
    if args.nav_level is not None and not args.evaluate:
        p.error("--nav-level is for evaluation or playback")
    if args.video:
        args.enable_cameras = True
    if args.evaluate and not (args.resume or args.calibrate):
        p.error("Evaluation requires --resume or --calibrate")
    if args.resume and (
        args.calibrate
        or args.terrain
        or args.config
        or args.skill_set
        or args.categorical_gait
        or args.disable_jump
        or args.disable_climb
        or args.no_scan_delta
    ):
        p.error("Checkpoint determines the terrain and architecture")
    if args.eval_family and not (args.evaluate and args.resume):
        p.error("--eval-family selects one terrain for a Mixed checkpoint evaluation")
    if args.mixed16:
        if args.evaluate or args.terrain or args.config:
            p.error("Mixed16 uses all single-terrain profiles. Evaluate with --eval-family and --resume.")
        if not args.resume:
            args.terrain = "flat"
    if not args.resume and not (args.terrain or args.config):
        p.error("Specify a single --terrain")
    if args.video and not args.evaluate:
        p.error("--video is for evaluation or playback")
    if min(args.iterations, args.save_interval, args.eval_steps, args.eval_attempts) < 1:
        p.error("Step, save and attempt counts must be positive")
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("RANK", "0"))
    if args.distributed != (world > 1) or (world > 1 and args.evaluate):
        p.error("Use --distributed only with torchrun for training")
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        args.device = f"cuda:{local}"
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
        if local < len(visible) and visible[local].strip().isdigit():
            args.kit_args += f" --/renderer/activeGpu={int(visible[local])}"
        args.output = args.output / f"rank{rank}"
        if args.resume and args.resume.is_dir():
            args.resume = args.resume / f"rank{rank}" / "last.pt"
    args.output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher(args)
    env = None
    try:
        import torch
        import torch.distributed as dist

        from go2w_nav.planner.networks.actor_critic import NavigationActorCritic
        from go2w_nav.planner.skill_interface.contracts import ARCHIVE_SKILL_NAMES, SKILL_NAMES
        from go2w_nav.planner.skill_interface.gait3 import GAIT3_SKILL_NAMES
        from go2w_nav.planner.skill_interface.loader import skill_hashes
        from go2w_nav.tasks.environment import NavigationEnv

        from ..common.checkpoint import load
        from .runner import train

        if world > 1:
            from datetime import timedelta

            torch.cuda.set_device(local)
            dist.init_process_group("nccl", timeout=timedelta(minutes=30))
        saved = load(args.resume, evaluation=args.evaluate) if args.resume else None
        archive_jump = saved is not None and saved["version"] == ARCHIVE_VERSION
        if saved and "terrain_configs" in saved:
            if args.evaluate:
                if not args.eval_family:
                    p.error("Mixed checkpoint requires --eval-family")
                saved["config"] = saved["terrain_configs"][args.eval_family]
            elif not args.mixed16:
                p.error("Mixed checkpoint requires --mixed16")
        elif args.eval_family or (saved and args.mixed16):
            p.error("Expected a mixed checkpoint")
        settings, ppo = resolve_run(args.terrain, args.config, saved)
        apply_ppo(args, ppo)
        if args.microbatch_size is None and saved:
            args.microbatch_size = saved.get("microbatch_size")
        if args.microbatch_size is not None and not 1 <= args.microbatch_size <= args.batch_size:
            p.error("--microbatch-size must be positive and at most the per-GPU --batch-size")
        cfg = PlannerConfig.from_mapping(settings)
        if cfg.legacy_skill_commands:
            raise ValueError("This Planner requires the current Gait and Climb commands")
        cfg.rank = rank
        for name in ("terrain", "num_envs", "pointcloud_dr", "seed"):
            if getattr(args, name) is not None:
                setattr(cfg, name, getattr(args, name))
        if args.vision_delay is not None:
            cfg.vision_delay_min_steps, cfg.vision_delay_max_steps = args.vision_delay
        if args.skill_set is not None:
            cfg.skill_set = args.skill_set
        if args.categorical_gait:
            cfg.categorical_gait = True
        if args.disable_jump:
            cfg.disable_jump = True
        if args.disable_climb:
            cfg.disable_climb = True
        if args.no_scan_delta:
            cfg.scan_delta = False
        if args.level is not None:
            cfg.initial_level = args.level
        if args.evaluate:
            if args.nav_level is not None:
                cfg.nav_level = args.nav_level
                cfg.randomize_navigation = True
                if cfg.course.goal_radii is None:
                    cfg.course.goal_radii = CourseConfig().goal_radii
            cfg.single_robot_playback = play and (args.num_envs is None or args.num_envs == 1)
            cfg.split = args.eval_split
            cfg.curriculum = False
            if args.seed is None:
                cfg.seed = 1042
            if (play or args.video) and args.num_envs is None:
                cfg.num_envs = 1
        elif saved and (world != saved["world"] or rank != settings["rank"] or cfg.num_envs != settings["num_envs"]):
            raise ValueError("Restore each rank with its original environment count")
        if not args.evaluate and cfg.split != "train":
            raise ValueError("Training requires the train split")
        cfg.validate()
        args.ppo = {k: getattr(args, k) for k in defaults}
        enabled_names = (
            ARCHIVE_SKILL_NAMES
            if archive_jump
            else (GAIT3_SKILL_NAMES if cfg.skill_set == "gait3" else SKILL_NAMES)
        )
        metadata = {
            "version": planner_version(cfg.skill_set, archive_jump=archive_jump),
            "skills": skill_hashes(cfg.skill_set, archive_jump=archive_jump),
            "enabled_skills": list(enabled_names),
            "config": asdict(cfg),
            "ppo": args.ppo,
            "world": world,
            "global_batch_size": args.batch_size * world,
            "microbatch_size": args.microbatch_size,
            "physics_dt": 0.005,
            "skill_dt": DT,
            "decision_dt": DT * SUBSTEPS,
            "source": str(args.resume or ""),
            "calibration": args.calibrate,
            "eval_mode": args.eval_mode if args.evaluate else None,
            "eval_attempts": args.eval_attempts if args.evaluate else None,
            "eval_steps": args.eval_steps if args.evaluate else None,
        }
        families = None
        if args.mixed16:
            from go2w_nav.tasks.mixed16 import profiles

            if args.lookahead != 0:
                raise ValueError("Mixed16 requires streaming rollouts (--lookahead 0)")
            families = profiles(cfg, saved)
            metadata.update(
                mixed16=True,
                terrain_configs={n: asdict(c) for n, c in families.items()},
                family_counts={n: c.num_envs for n, c in families.items()},
                global_family_counts={n: c.num_envs * world for n, c in families.items()},
            )
        (args.output / "config.json").write_text(json.dumps(metadata, indent=2))
        env = NavigationEnv(cfg, args.device, families=families, archive_jump=archive_jump)
        model = NavigationActorCritic(
            4 if cfg.scan_delta else 0,
            cfg.categorical_gait,
            archive_jump=archive_jump,
            skill_set=cfg.skill_set,
        ).to(env.device)
        if saved:
            model.load_state_dict(saved["model"])
        if world > 1:
            for param in model.parameters():
                dist.broadcast(param.data, src=0)
        if args.evaluate:
            from go2w_nav.tasks.evaluation.evaluator import evaluate

            evaluate(env, model.eval(), args, launcher.app)
        else:
            train(env, model, args, metadata, saved)
        print("Skill Planner finished", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.env.close()
        if "torch" in locals() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        launcher.app.close()
