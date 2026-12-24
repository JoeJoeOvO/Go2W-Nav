"""Fixed-level evaluation, playback and control probes."""

import json

from go2w_nav.planner.skill_interface.contracts import ARCHIVE_SKILL_NAMES, SKILL_NAMES
from go2w_nav.planner.skill_interface.gait3 import GAIT3_SKILL_NAMES

from .probes import probe


def evaluate(env, model, args, app):
    from contextlib import ExitStack

    import torch

    with ExitStack() as stack, torch.no_grad():
        video = None
        if args.play or args.video:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            goal_marker = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/CurrentGoal",
                    markers={
                        "goal": sim_utils.SphereCfg(
                            radius=0.105, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.95, 0.23))
                        )
                    },
                )
            )
        if args.video:
            import imageio.v2 as imageio
            import numpy as np
            import omni.replicator.core as rep
            from PIL import Image, ImageDraw, ImageFont

            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 22)
            except OSError:
                font = ImageFont.load_default()

            product = rep.create.render_product(env.env.cfg.viewer.cam_prim_path, (1280, 720))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach([product])
            stack.callback(rgb.detach)
            video = stack.enter_context(
                imageio.get_writer(str(args.output / "replay.mp4"), fps=10, codec="libx264", quality=8)
            )
        rows = stack.enter_context((args.output / "episodes.jsonl").open("w"))
        trace = stack.enter_context((args.output / "trace.jsonl").open("w")) if args.play or args.calibrate else None
        count = torch.zeros_like(env.ids)
        wins = 0
        metrics = {}

        def count_event(key, values):
            metrics[key] = metrics.get(key, 0) + (values * (count < args.eval_attempts)).sum()

        is_gait3 = getattr(model, "skill_set", getattr(env.config, "skill_set", "default")) == "gait3"
        skill_names = GAIT3_SKILL_NAMES if is_gait3 else (ARCHIVE_SKILL_NAMES if env.skills.archive_jump else SKILL_NAMES)
        num_frames = 0
        probes = 0
        landed = 0
        for t in range(args.eval_steps):
            if not app.is_running():
                break
            obs = env.observe()
            allowed = env.skills.allowed()
            busy = env.skills.busy.clone()
            if args.calibrate:
                skill, command = probe(args.calibrate, allowed, gait_vx_max=env.config.gait_vx_max)
            else:
                action = model.sample(obs, allowed, deterministic=args.eval_mode == "mean")
                skill, command = action["skill"], action["command"]
            if args.play or video:
                target = env.course.goal()[:1] + env.origin[:1]
                target[:, 2] += 0.12
                goal_marker.visualize(translations=target)
                pos = env.robot.data.root_pos_w[0].cpu().tolist()
                env.env.sim.set_camera_view([pos[0] - 1.1, pos[1] - 3.6, pos[2] + 1.35], [pos[0] + 0.7, pos[1], pos[2]])
            if env.skills.archive_jump:
                probes += int(((skill == 2) & ~busy & (count < args.eval_attempts)).sum())
            reward, result, _ = env.step(skill, command)
            free = allowed.sum(-1) > 1
            for i, name in enumerate(skill_names):
                count_event(name + "_legal", allowed[:, i] & free)
                count_event(name + "_selected", (skill == i) & free)
                count_event(name + "_ticks", result["ticks"] * (skill == i))
            if not is_gait3:
                for i, name in enumerate(("rolling", "trot", "bound")):
                    count_event(name + "_ticks", result["ticks"] * (result["gait_mode"] == i))
            for name in ("outside", "pit", "fall", "timeout"):
                count_event(name, result[name])
            if env.skills.archive_jump:
                count_event("jump_failed", result["jump_failed"])
                landed += int((result["jump_landed"] & (count < args.eval_attempts)).sum())
            done = result["done"]
            ids = env.ids[done & (count < args.eval_attempts)]
            for i in ids.tolist():
                win = bool(result["won"][i])
                wins += win
                record = {k: val[i].item() for k, val in result.items()}
                record.update(env=i, episode=int(count[i]), terrain=env.config.terrain, split=env.config.split)
                print(json.dumps(record), file=rows, flush=True)
            count[ids] += 1
            if trace:
                print(
                    json.dumps(
                        {
                            "t": t,
                            "skill": skill_names[int(skill[0])],
                            "allowed": allowed[0].tolist(),
                            "goal": obs["goal"][0].tolist(),
                            "scan_delta": obs["scan_delta"][0].tolist(),
                            "locked": bool(busy[0]),
                            "gate": int(result["stage_before"][0]),
                            "gait_mode": int(result["gait_mode"][0]),
                            "executed_ticks": int(result["ticks"][0]),
                            "u": command[0].tolist(),
                            "reward": float(reward[0]),
                            "done": bool(done[0]),
                        }
                    ),
                    file=trace,
                )
            if video:
                for _ in range(5 if t == 0 else 1):
                    env.env.sim.render()
                pixels = rgb.get_data()
                if pixels.size:
                    frame = Image.fromarray(np.asarray(pixels)[:, :, :3].copy())
                    current = skill_names[int(skill[0])]
                    if current == "gait":
                        current += " / " + ("rolling", "trot", "bound")[int(result["gait_mode"][0])]
                    label = (
                        f"{env.config.terrain} L{env.config.initial_level}    Gate {int(result['stage_before'][0]) + 1}"
                        f"    {current}    {(t + 1) * 0.1:.1f} s"
                    )
                    ImageDraw.Draw(frame).text(
                        (25, 25), label, font=font, fill="white", stroke_width=2, stroke_fill="black"
                    )
                    video.append_data(np.asarray(frame))
                    num_frames += 1
            if not args.play and (count >= args.eval_attempts).all():
                break
        attempts = int(count.sum())
        radii = env.config.course.goal_radii
        nav_level = env.config.initial_level if env.config.nav_level is None else env.config.nav_level
        summary = {
            "nav_level": nav_level if radii is not None else None,
            "goal_radius_m": radii[nav_level] if radii is not None else None,
            "diagnostics": {k: int(v) for k, v in metrics.items()},
            "episodes": attempts,
            "wins": wins,
            "success_rate": wins / attempts if attempts else None,
            "incomplete": int((count < args.eval_attempts).sum()),
            "enabled_skills": list(skill_names),
            "video_frames": num_frames,
            "calibration": args.calibrate,
            "mode": args.eval_mode,
        }
        if env.skills.archive_jump:
            summary.update(jump_starts=probes, jump_landings=landed)
        if video and not num_frames:
            raise RuntimeError("Camera returned no video frames")
        (args.output / "evaluation.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
