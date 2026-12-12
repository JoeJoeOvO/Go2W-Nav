"""Climb playback with a manual command panel or an automated headless sweep."""
import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--seconds", type=float, default=45)
parser.add_argument("--cycles", type=int, default=0, help="0 repeats until the window closes")
parser.add_argument("--sweep", action="store_true", help="use the former automatic speed/platform sweep in the GUI")
parser.add_argument("--ae", type=Path)
parser.add_argument("--record-latents", type=Path)
parser.add_argument("--small-scene-buffers", action="store_true")
parser.add_argument("--platform-seed", type=int, default=20261203)
parser.add_argument("--platform-count", type=int, default=7)
parser.add_argument("--min-platform-height", type=float, default=0.10)
parser.add_argument("--max-platform-height", type=float, default=0.90)
parser.add_argument("--train-max-platform-height", type=float, default=0.80)
parser.add_argument("--initial-speed", type=float, default=0.70)
parser.add_argument("--initial-platform-height", type=float, default=0.50)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.seconds <= 0 or args.cycles < 0 or not args.checkpoint.is_file():
    parser.error("Provide an existing checkpoint, positive seconds and nonnegative cycles")
if args.record_latents and not args.ae:
    parser.error("--record-latents requires --ae")
if not 2 <= args.platform_count <= 7:
    parser.error("--platform-count must be between 2 and 7")
if not 0.0 < args.min_platform_height < args.max_platform_height:
    parser.error("platform heights must be positive and min < max")
if not args.min_platform_height <= args.train_max_platform_height <= args.max_platform_height:
    parser.error("--train-max-platform-height must lie inside the playback height range")
if not math.isfinite(args.initial_speed) or not math.isfinite(args.initial_platform_height):
    parser.error("initial speed and platform height must be finite")
if args.initial_platform_height <= 0:
    parser.error("--initial-platform-height must be positive")

launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import torch

    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.terrain_free_loco.evaluation.playback_endings import PlaybackEndings

    task = "Go2W-Nav-Climb-v0"
    sweep_mode = args.headless or args.sweep
    speed_cases = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    train_speed_range = (0.5, 1.0)
    train_height_range = (args.min_platform_height, args.train_max_platform_height)

    rng = random.Random(args.platform_seed)
    span = args.max_platform_height - args.min_platform_height
    sweep_heights = [
        rng.uniform(
            args.min_platform_height + span * index / args.platform_count,
            args.min_platform_height + span * (index + 1) / args.platform_count,
        )
        for index in range(args.platform_count - 1)
    ]
    sweep_heights.append(args.max_platform_height)
    rng.shuffle(sweep_heights)
    sweep_heights = tuple(round(height, 3) for height in sweep_heights)

    def make_environment(platform_heights, speed):
        cfg, agent_cfg = configs(task, play=True)
        cfg.scene.num_envs = 1
        cfg.sim.device = args.device
        cfg.episode_length_s = args.seconds
        cfg.viewer.eye = (-2.4, -2.0, 1.25)
        cfg.viewer.lookat = (0.3, 0.0, 0.35)
        cfg.viewer.origin_type = "asset_root"
        cfg.viewer.asset_name = "robot"
        cfg.viewer.env_index = 0
        cfg.commands.base_velocity.debug_vis = False
        sequence_cfg = cfg.scene.terrain.terrain_generator.sub_terrains["high_platform_sequence"]
        sequence_cfg.platform_heights = tuple(platform_heights)
        command_ranges = cfg.commands.base_velocity.ranges
        command_ranges.lin_vel_x = (speed, speed)
        command_ranges.lin_vel_y = (0.0, 0.0)
        command_ranges.heading = (0.0, 0.0)
        command_limits = cfg.commands.base_velocity.limit_ranges
        command_limits.lin_vel_x = (speed, speed)
        command_limits.lin_vel_y = (0.0, 0.0)
        command_limits.heading = (0.0, 0.0)
        if args.small_scene_buffers:
            from go2w_nav.terrain_free_loco.evaluation.latent_recording import configure_small_scene

            configure_small_scene(cfg)
        wrapped = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent_cfg.clip_actions)
        if not args.headless and wrapped.unwrapped._window is not None:
            wrapped.unwrapped._window.ui_window.visible = False
        command_term = wrapped.unwrapped.command_manager.get_term("base_velocity")
        command_term.cfg.ranges.lin_vel_x = (speed, speed)
        command_term.cfg.ranges.lin_vel_y = (0.0, 0.0)
        command_term.cfg.ranges.heading = (0.0, 0.0)
        wrapped.reset()
        return wrapped, agent_cfg, command_term

    def rebuild_platform(environment, platform_height):
        """Recreate a static platform collider and the policy's cached terrain ray-cast mesh."""
        import numpy as np
        import omni.physx
        import omni.usd
        import trimesh
        from pxr import UsdGeom

        import isaaclab.sim as sim_utils
        from isaaclab.sensors.ray_caster import RayCaster
        from isaaclab.utils.warp import convert_to_warp_mesh

        mesh_path = "/World/ground/terrain"
        mesh_prim = sim_utils.get_first_matching_child_prim(
            mesh_path, lambda prim: prim.GetTypeName() == "Mesh"
        )
        if mesh_prim is None or not mesh_prim.IsValid():
            raise RuntimeError(f"Unable to find the Climb terrain mesh below {mesh_path}")
        mesh = UsdGeom.Mesh(mesh_prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        transform = np.array(omni.usd.get_world_transform_matrix(mesh_prim)).T
        terrain_points = np.matmul(points, transform[:3, :3].T) + transform[:3, 3]
        terrain_indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        thin_platform_top = terrain_points[:, 2] > 1.0e-6
        if not thin_platform_top.any():
            raise RuntimeError("The Climb terrain mesh contains no platform footprint")
        footprint = terrain_points[thin_platform_top]
        min_xy = footprint[:, :2].min(axis=0)
        max_xy = footprint[:, :2].max(axis=0)
        center_xy = 0.5 * (min_xy + max_xy)
        platform_size = (float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1]), platform_height)

        platform_path = "/World/ClimbPlatform"
        stage = sim_utils.get_current_stage()
        if stage.GetPrimAtPath(platform_path).IsValid():
            sim_utils.delete_prim(platform_path, stage=stage)
        terrain_material = environment.unwrapped.cfg.scene.terrain.physics_material
        platform_cfg = sim_utils.CuboidCfg(
            size=platform_size,
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=terrain_material.static_friction,
                dynamic_friction=terrain_material.dynamic_friction,
                friction_combine_mode=terrain_material.friction_combine_mode,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.55, 0.55),
                roughness=0.8,
                metallic=0.0,
            ),
        )
        platform_cfg.func(
            platform_path,
            platform_cfg,
            translation=(float(center_xy[0]), float(center_xy[1]), 0.5 * platform_height),
        )

        platform_mesh = trimesh.creation.box(
            extents=platform_size,
            transform=trimesh.transformations.translation_matrix(
                (float(center_xy[0]), float(center_xy[1]), 0.5 * platform_height)
            ),
        )
        ray_points = np.concatenate((terrain_points, np.asarray(platform_mesh.vertices)), axis=0)
        ray_indices = np.concatenate(
            (terrain_indices, np.asarray(platform_mesh.faces).reshape(-1) + len(terrain_points)), axis=0
        )
        RayCaster.meshes[mesh_path] = convert_to_warp_mesh(ray_points, ray_indices, device=environment.device)
        environment.unwrapped.sim.reset()
        environment.reset()
        ray_origin = (float(center_xy[0]), float(center_xy[1]), float(platform_height + 2.0))
        hit = omni.physx.get_physx_scene_query_interface().raycast_closest(
            ray_origin, (0.0, 0.0, -1.0), 4.0
        )
        collision_height = float(hit["position"][2]) if hit["hit"] else float("nan")
        side_origin = (
            float(min_xy[0] - 1.0),
            float(center_xy[1]),
            float(min(0.2, 0.5 * platform_height)),
        )
        side_hit = omni.physx.get_physx_scene_query_interface().raycast_closest(
            side_origin, (1.0, 0.0, 0.0), 2.0
        )
        collision_side_x = float(side_hit["position"][0]) if side_hit["hit"] else float("nan")
        mesh_height = float(platform_mesh.vertices[:, 2].max())
        if not math.isfinite(collision_side_x) or abs(collision_side_x - float(min_xy[0])) > 0.005:
            raise RuntimeError(
                f"Climb platform side collider is invalid: expected x={min_xy[0]:.3f}, "
                f"measured x={collision_side_x:.3f}"
            )
        print(
            f"CLIMB_PLATFORM_COLLIDER_RECREATED height={platform_height:.3f} "
            f"mesh_top={mesh_height:.3f} collision_top={collision_height:.3f} "
            f"collision_side_x={collision_side_x:.3f} size={platform_size}",
            flush=True,
        )
        return mesh_height, collision_height

    # Manual mode keeps only a 1 mm terrain footprint; the real platform is a
    # separately recreated static collider so PhysX never uses a deformed mesh.
    initial_heights = sweep_heights if sweep_mode else (0.001,)
    env, agent, term = make_environment(initial_heights, args.initial_speed)
    initial_mesh_height = args.initial_platform_height
    initial_collision_height = args.initial_platform_height
    if sweep_mode:
        print(
            f"CLIMB_PLATFORMS seed={args.platform_seed} heights_m={list(sweep_heights)} "
            f"train_max_m={args.train_max_platform_height:.3f}",
            flush=True,
        )
    else:
        initial_mesh_height, initial_collision_height = rebuild_platform(env, args.initial_platform_height)
        print(
            f"CLIMB_ENV_REBUILT revision=0 vx={args.initial_speed:.3f} "
            f"platform_height={args.initial_platform_height:.3f}",
            flush=True,
        )

    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if state["task"] != task:
        raise ValueError("Expected a Climb checkpoint")
    obs = env.get_observations()
    params = dict(state["cfg"]["policy"])
    params.pop("class_name")
    policy = ActorCritic(obs, state["cfg"]["obs_groups"], env.num_actions, **params).to(args.device)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    policy.eval()

    adapter = None
    if args.ae:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import LatentRecorder

        adapter = LatentRecorder(args.ae, args.checkpoint, "climb", args.device, args.record_latents)

    endings = PlaybackEndings()
    control = None
    if not args.headless:
        import omni.ui as ui

        if sweep_mode:
            window = ui.Window("Climb Command Sweep", width=340, height=220)
            with window.frame:
                with ui.VStack(spacing=6):
                    title = ui.Label("Automatic climb sweep", height=32, word_wrap=True)
                    status = ui.Label("", height=42, word_wrap=True)
                    ending_label = ui.Label(endings.label(), height=42, word_wrap=True)
        else:
            window = ui.Window("Climb Command Console", width=330, height=285)
            control = {
                "revision": 0,
                "confirm_requested": False,
                "enter_down": False,
                "speed": args.initial_speed,
                "platform_height": args.initial_platform_height,
                "extrapolated": (),
            }
            models = {}

            def confirm_command():
                speed = models["speed"].as_float
                platform_height = models["platform_height"].as_float
                if not math.isfinite(speed) or not math.isfinite(platform_height):
                    status.text = "Invalid input: values must be finite"
                    return
                if platform_height <= 0:
                    status.text = "Invalid platform height: must be positive"
                    return
                extrapolated = []
                if not train_speed_range[0] <= speed <= train_speed_range[1]:
                    extrapolated.append("vx")
                if not train_height_range[0] <= platform_height <= train_height_range[1]:
                    extrapolated.append("height")
                control["speed"] = speed
                control["platform_height"] = platform_height
                control["extrapolated"] = tuple(extrapolated)
                control["revision"] += 1
                extra = f' (extrapolation: {", ".join(extrapolated)})' if extrapolated else ""
                status.text = f'Queued #{control["revision"]}{extra}; rebuilding environment...'

            with window.frame:
                with ui.VStack(spacing=4):
                    ui.Label("CLIMB", height=18, style={"font_size": 16})
                    status = ui.Label("Applied #0", height=24, word_wrap=True)
                    ending_label = ui.Label(endings.label(), height=42, word_wrap=True)
                    ui.Separator(height=2)
                    field_specs = (
                        ("speed", "Linear vx (m/s)", args.initial_speed, train_speed_range),
                        (
                            "platform_height",
                            "Platform height (m)",
                            args.initial_platform_height,
                            train_height_range,
                        ),
                    )
                    actual_labels = {}
                    for name, label, initial, bounds in field_specs:
                        with ui.VStack(height=42, spacing=0):
                            with ui.HStack(height=24, spacing=4):
                                ui.Label(label, width=128, alignment=ui.Alignment.LEFT_CENTER)
                                model = ui.SimpleFloatModel(initial)
                                ui.FloatField(model=model, width=70)
                                models[name] = model
                                ui.Label(f"[{bounds[0]:.2f}, {bounds[1]:.2f}]", width=92)
                            actual_labels[name] = ui.Label("Actual: --", height=16, style={"color": 0xFFB8B8B8})
                    ui.Button("CONFIRM  /  ENTER", height=32, clicked_fn=confirm_command)

            def window_pressed_key(key_index, key_flags, key_down):
                import carb.input

                key_mod = key_flags & ~ui.Widget.FLAG_WANT_CAPTURE_KEYBOARD
                key = carb.input.KeyboardInput(key_index)
                is_enter = key in (
                    carb.input.KeyboardInput.ENTER,
                    carb.input.KeyboardInput.NUMPAD_ENTER,
                )
                if is_enter and key_mod == 0:
                    if key_down and not control["enter_down"]:
                        control["confirm_requested"] = True
                    control["enter_down"] = key_down

            window.set_key_pressed_fn(window_pressed_key)

    def try_dock_panel():
        if env.unwrapped._window is not None:
            env.unwrapped._window.ui_window.visible = False
        for settings_title in ("Simulation Settings", "Simulation settings"):
            settings_window = ui.Workspace.get_window(settings_title)
            if settings_window:
                settings_window.visible = False
        viewport = next((item for item in ui.Workspace.get_windows() if item.title.startswith("Viewport")), None)
        if viewport:
            window.dock_in(viewport, ui.DockPosition.RIGHT, 0.30 if not sweep_mode else 0.25)
            window.focus()
            print("CLIMB_UI_DOCKED_RIGHT", viewport.title, flush=True)
            return True
        return False

    steps_per_case = max(1, round(args.seconds / env.unwrapped.step_dt))
    step = 0
    episode_step = 0
    case = -1
    docked = False
    applied_revision = 0
    current_speed = args.initial_speed
    current_height = args.initial_platform_height
    actual_mesh_height = initial_mesh_height
    actual_collision_height = initial_collision_height

    with torch.inference_mode():
        while launcher.app.is_running() and (
            not sweep_mode or args.cycles == 0 or step < args.cycles * len(speed_cases) * steps_per_case
        ):
            tick = time.monotonic()
            if not args.headless and not docked and step >= 2:
                docked = try_dock_panel()

            if sweep_mode:
                index = (step // steps_per_case) % len(speed_cases)
                if index != case:
                    case = index
                    current_speed = speed_cases[case]
                    term.cfg.ranges.lin_vel_x = (current_speed, current_speed)
                    term.cfg.ranges.lin_vel_y = (0.0, 0.0)
                    term.cfg.ranges.heading = (0.0, 0.0)
                    env.reset()
                    print("CLIMB_CMD", case + 1, "vx", current_speed, "heading", 0.0, flush=True)
            else:
                if control["confirm_requested"]:
                    control["confirm_requested"] = False
                    confirm_command()
                if applied_revision != control["revision"]:
                    requested_revision = control["revision"]
                    current_speed = control["speed"]
                    current_height = control["platform_height"]
                    status.text = f"Rebuilding #{requested_revision}: height={current_height:.3f} m..."
                    launcher.app.update()
                    actual_mesh_height, actual_collision_height = rebuild_platform(env, current_height)
                    term.cfg.ranges.lin_vel_x = (current_speed, current_speed)
                    term.cfg.ranges.lin_vel_y = (0.0, 0.0)
                    term.cfg.ranges.heading = (0.0, 0.0)
                    obs = env.get_observations()
                    episode_step = 0
                    applied_revision = requested_revision
                    extra = (
                        f' (extrapolation: {", ".join(control["extrapolated"])})'
                        if control["extrapolated"]
                        else ""
                    )
                    height_error = abs(actual_collision_height - current_height)
                    if not math.isfinite(actual_collision_height) or height_error > 0.005:
                        status.text = (
                            f"Height sync error #{applied_revision}: requested={current_height:.3f}, "
                            f"collision={actual_collision_height:.3f}"
                        )
                    else:
                        status.text = f"Applied #{applied_revision}{extra}; environment reset"
                    print(
                        f"CLIMB_ENV_REBUILT revision={applied_revision} vx={current_speed:.3f} "
                        f"platform_height={current_height:.3f}",
                        flush=True,
                    )

            term.time_left[:] = float("inf")
            term.is_standing_env[:] = False
            term.is_heading_env[:] = True
            term.heading_target[:] = 0.0
            term.command[:, 0] = current_speed
            term.command[:, 1] = 0.0
            term._update_command()
            obs = env.get_observations()
            action = policy.act_inference(obs)
            if adapter:
                action = adapter(action, term.command, case if sweep_mode else applied_revision)
            obs, _, done, _ = env.step(action)
            if endings.record(done, env.unwrapped.termination_manager) and not args.headless:
                ending_label.text = endings.label()

            if not args.headless and step % 5 == 0:
                robot = env.unwrapped.scene["robot"]
                velocity = robot.data.root_lin_vel_b[0]
                if sweep_mode:
                    title.text = f"{case + 1}/{len(speed_cases)}  CMD vx={current_speed:.2f} m/s"
                    status.text = (
                        f"ACT vx={velocity[0].item():+.2f} m/s   "
                        f"elapsed={episode_step * env.unwrapped.step_dt:.1f}/{args.seconds:.0f}s"
                    )
                else:
                    actual_labels["speed"].text = f"Actual: {velocity[0].item():+.3f} m/s"
                    actual_labels["platform_height"].text = (
                        f"Actual mesh/collision: {actual_mesh_height:.3f} / {actual_collision_height:.3f} m"
                    )

            step += 1
            episode_step += 1
            if not args.headless:
                time.sleep(max(0, env.unwrapped.step_dt - (time.monotonic() - tick)))

    if adapter:
        adapter.save(
            complete=sweep_mode and args.cycles > 0 and step >= args.cycles * len(speed_cases) * steps_per_case,
            speeds=list(speed_cases) if sweep_mode else [current_speed],
            platform_height=None if sweep_mode else current_height,
            heading=0.0,
            **endings.metadata(),
        )
    print(f"CLIMB_PLAY_OK steps={step} {endings.summary()}", flush=True)
    env.close()
except Exception:
    import os
    import traceback

    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    launcher.app.close()
