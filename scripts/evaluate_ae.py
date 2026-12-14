"""Offline reconstruction or matched original/AE skill rollouts."""

import argparse, json, os, sys, hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def rollout():
    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", choices=["gait", "climb", "jump"], required=True)
    p.add_argument("--mode", choices=["original", "ae"], required=True)
    p.add_argument("--ae", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=31415)
    p.add_argument("--num-envs", type=int, default=64)
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    if a.output.exists():
        p.error("Output exists")
    launcher = AppLauncher(a)
    try:
        import numpy as np
        import torch
        import gymnasium as gym
        from go2w_nav.terrain_free_loco.tasks import configs
        from go2w_nav.common.rl.modules import ActorCritic
        from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper
        from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
        from isaaclab.utils.io import dump_yaml

        a.output.mkdir(parents=True)
        task = f"Go2W-Nav-{a.skill.title()}-v0"
        cfg, agent = configs(task, play=False)
        cfg.seed = a.seed
        cfg.scene.num_envs = a.num_envs
        cfg.sim.device = a.device
        cfg.observations.policy.enable_corruption = False
        cfg.observations.critic.enable_corruption = False
        for c in vars(cfg.commands).values():
            if hasattr(c, "debug_vis"):
                c.debug_vis = False
        if a.skill == "gait":
            cfg.commands.base_velocity.resampling_time_range = (100.0, 100.0)
        if a.skill == "climb":
            cfg.scene.terrain.terrain_generator.num_cols = 40
            cfg.scene.terrain.max_init_terrain_level = 35
            cfg.scene.terrain.terrain_generator.curriculum = True
            cfg.curriculum.terrain_levels = None
        from go2w_nav.common.skill_components.unitree_actuators import UnitreeActuatorCfg, UnitreeActuator

        for motor in cfg.scene.robot.actuators.values():
            if not isinstance(motor, UnitreeActuatorCfg) or (motor.min_delay, motor.max_delay) != (1, 4):
                raise ValueError("Evaluation requires UnitreeActuatorCfg delays 1..4")
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        assert state["task"] == task
        env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=state["cfg"].get("clip_actions"))
        base = env.unwrapped
        robot = base.scene["robot"]
        obs = env.get_observations()
        if not all(isinstance(m, UnitreeActuator) for m in robot.actuators.values()):
            raise ValueError("Runtime actuator mismatch")
        pc = dict(state["cfg"]["policy"])
        pc.pop("class_name")
        policy = ActorCritic(obs, state["cfg"]["obs_groups"], env.num_actions, **pc).to(a.device)
        policy.load_state_dict(state["model_state_dict"], strict=True)
        policy.eval()
        ae, ae_state = load_autoencoder(a.ae, a.device)
        assert ae_state["config"]["checkpoint_hashes"][a.skill] == hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
        # Ensure actual action mapping matches the mapping used to collect AE data.
        interface = []
        for name in base.action_manager.active_terms:
            t = base.action_manager.get_term(name)

            def value(x):
                if torch.is_tensor(x):
                    return (x[0] if x.ndim == 2 else x).detach().cpu().tolist()
                return x

            interface.append(
                dict(
                    name=name,
                    type=type(t).__name__,
                    joints=t._joint_names,
                    scale=value(t._scale),
                    offset=value(t._offset),
                )
            )
        assert interface == ae_state["config"]["action_interface"]
        command = base.command_manager.get_term("parkour" if a.skill == "jump" else "base_velocity")
        initial = {
            "root": robot.data.root_state_w.detach().cpu().numpy(),
            "joint": robot.data.joint_pos.detach().cpu().numpy(),
            "command": command.command.detach().cpu().numpy(),
        }
        np.savez(a.output / "initial.npz", **initial)
        dump_yaml(str(a.output / "env.yaml"), cfg)
        n = env.num_envs
        active = torch.ones(n, dtype=torch.bool, device=a.device)
        sums = {
            k: torch.zeros(n, device=a.device)
            for k in [
                "return",
                "steps",
                "action_mse",
                "leg_error_sq",
                "wheel_error_sq",
                "power",
                "vx_error_sq",
                "yaw_error_sq",
                "height_error_sq",
                "roll_error_sq",
                "pitch_error_sq",
            ]
        }
        crossed = torch.zeros_like(active)
        deviated = torch.zeros_like(active)
        records = []
        snap = {}
        original_compute = base.termination_manager.compute

        def capture():
            done = original_compute()
            snap["position"] = (robot.data.root_pos_w - base.scene.env_origins).clone()
            snap["gravity"] = robot.data.projected_gravity_b.clone()
            if a.skill == "jump":
                for key in [
                    "touchdown_seen",
                    "touchdown_error",
                    "flight_peak_height",
                    "air_seen",
                    "task_success",
                    "reset_mode",
                ]:
                    snap[key] = getattr(command, key).clone()
            return done

        base.termination_manager.compute = capture
        with torch.inference_mode():
            for step in range(base.max_episode_length + 2):
                raw = policy.act_inference(obs)
                reconstructed, z = ae(raw)
                if not torch.isfinite(reconstructed).all():
                    raise ValueError("Nonfinite AE actions")
                err = reconstructed - raw
                sums["action_mse"] += ((err / ae.scale).square().mean(-1)) * active
                sums["leg_error_sq"] += (err[:, :12] * 0.25).square().mean(-1) * active
                sums["wheel_error_sq"] += (err[:, 12:] * 10).square().mean(-1) * active
                sums["power"] += (robot.data.applied_torque * robot.data.joint_vel).abs().sum(-1) * active
                if a.skill == "gait":
                    c = command.command
                    g = robot.data.projected_gravity_b
                    sums["vx_error_sq"] += (robot.data.root_lin_vel_b[:, 0] - c[:, 0]).square() * active
                    sums["yaw_error_sq"] += (robot.data.root_ang_vel_b[:, 2] - c[:, 2]).square() * active
                    sums["height_error_sq"] += (
                        robot.data.root_pos_w[:, 2] - base.scene.env_origins[:, 2] - c[:, 3]
                    ).square() * active
                    sums["roll_error_sq"] += (torch.atan2(-g[:, 1], -g[:, 2]) - c[:, 10]).square() * active
                    sums["pitch_error_sq"] += (torch.asin(g[:, 0].clamp(-1, 1)) - c[:, 11]).square() * active
                obs, reward, done, extra = env.step(raw if a.mode == "original" else reconstructed)
                sums["return"] += reward * active
                sums["steps"] += active
                if a.skill == "climb":
                    xyz = snap["position"]
                    over = (xyz[:, 0] >= 1.5) & (xyz[:, 0] <= 3.0)
                    deviated |= active & over & (xyz[:, 1].abs() > 1.0)
                    crossed |= active & (xyz[:, 0] >= 3.0) & (xyz[:, 1].abs() <= 1.0) & (snap["gravity"][:, 2] < -0.7)
                finished = active & done.bool()
                for i in finished.nonzero().flatten().tolist():
                    r = {
                        "env_id": i,
                        **{k: float(v[i]) for k, v in sums.items()},
                        "terminated": bool(base.termination_manager.terminated[i]),
                        "termination_terms": {
                            name: bool(base.termination_manager.get_term(name)[i])
                            for name in base.termination_manager.active_terms
                        },
                    }
                    if a.skill == "climb":
                        from go2w_nav.terrain_free_loco.skills.climb.envs.high_platform_env_cfg import (
                            high_platform_env_mask,
                        )

                        on_plat = bool(high_platform_env_mask(base)[i])
                        r.update(
                            on_platform=on_plat,
                            platform_crossed_proxy=bool(on_plat and crossed[i] and ~deviated[i]),
                            terrain_level=int(base.scene.terrain.terrain_levels[i]),
                        )
                    if a.skill == "jump":
                        r.update({key: float(snap[key][i]) for key in ["flight_peak_height", "reset_mode"]})
                        r.update({key: bool(snap[key][i]) for key in ["touchdown_seen", "air_seen", "task_success"]})
                        r["touchdown_error"] = (
                            float(snap["touchdown_error"][i]) if torch.isfinite(snap["touchdown_error"][i]) else None
                        )
                    records.append(r)
                active[finished] = False
                if not active.any():
                    break
        if active.any():
            raise ValueError("Not all initial episodes completed")
        result = {
            "skill": a.skill,
            "mode": a.mode,
            "seed": a.seed,
            "ae_sha256": hashlib.sha256(a.ae.read_bytes()).hexdigest(),
            "episodes": records,
            "notes": "One initial episode per environment; same seeds and initial states checked separately. Gait commands held fixed; Climb crossing is a geometric proxy, not a validated benchmark.",
        }
        (a.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print("AE_EVAL_OK", a.skill, a.mode, len(records), flush=True)
        env.close()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    chooser = argparse.ArgumentParser(description=__doc__, add_help=False)
    chooser.add_argument("--mode", choices=["offline", "original", "ae"])
    args, _ = chooser.parse_known_args()
    if args.mode in ("original", "ae"):
        rollout()
    else:
        from go2w_nav.terrain_free_loco.prior.cli import evaluate_main

        evaluate_main()
