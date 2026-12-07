"""Jump playback with a manual target panel or an automated headless sweep."""

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--cycles", type=int, default=0, help="0 repeats until the window closes")
parser.add_argument("--steps", type=int, default=0, help="Optional step limit; 0 is unlimited")
parser.add_argument("--sweep", action="store_true", help="use the former 27-case automatic sweep in the GUI")
parser.add_argument("--ae", type=Path)
parser.add_argument("--record-latents", type=Path)
parser.add_argument("--small-scene-buffers", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.task = "Go2W-Nav-Jump-v0"
args.num_envs = 1
args.jump_sweep = args.headless or args.sweep
args.sweep_cycles = args.cycles
if args.cycles < 0 or args.steps < 0:
    parser.error("--cycles and --steps must be nonnegative")
if not args.checkpoint.is_file():
    parser.error("Checkpoint does not exist")
if args.record_latents and not args.ae:
    parser.error("--record-latents requires --ae")

launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import torch
    import isaaclab.sim as sim_utils

    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.terrain_free_loco.tasks import configs
    from isaaclab.terrains import TerrainImporter

    class GrayFlatTerrainImporter(TerrainImporter):
        """Large matte-gray collision box without the default grid texture."""

        def import_ground_plane(self, name, size=None):
            import trimesh

            del size
            mesh = trimesh.creation.box(extents=(60.0, 60.0, 1.0))
            mesh.apply_translation((0.0, 0.0, -0.5))
            self.import_mesh(name, mesh)

    cfg, agent = configs(args.task, play=True)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.viewer.eye = (-2.4, -2.0, 1.25)
    cfg.viewer.lookat = (0.3, 0.0, 0.35)
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.env_index = 0
    # Playback evaluates the learned jump command on a featureless plane.  Keep
    # the reference bank and command term, but bypass its obstacle-mesh importer.
    cfg.scene.terrain.class_type = GrayFlatTerrainImporter
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.45, 0.45, 0.45),
        roughness=0.8,
        metallic=0.0,
    )
    cfg.commands.parkour.forward_speed_range = (0.1, 2.0)
    cfg.commands.parkour.speed_endpoint_probability = 0.0
    cfg.commands.parkour.collect_evaluation_records = True
    line_x = cfg.commands.parkour.front_leg_takeoff_line_x
    fixed_speed = 1.0
    if args.jump_sweep:
        command_schedule = tuple(
            (height, line_x + distance, lateral, fixed_speed)
            for height in (0.1, 0.2, 0.3)
            for lateral in (-0.25, 0.0, 0.25)
            for distance in (0.3, 0.65, 1.0)
        )
    else:
        command_schedule = ((0.2, line_x + 0.65, 0.0, fixed_speed),)
    cfg.commands.parkour.command_schedule = command_schedule
    if args.small_scene_buffers:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import configure_small_scene

        configure_small_scene(cfg)

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
    if not args.headless and env.unwrapped._window is not None:
        env.unwrapped._window.ui_window.visible = False
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if state["task"] != args.task:
        raise ValueError("Checkpoint task does not match --task")
    obs = env.get_observations()
    policy_cfg = dict(state["cfg"]["policy"])
    policy_cfg.pop("class_name")
    policy = ActorCritic(obs, state["cfg"]["obs_groups"], env.num_actions, **policy_cfg).to(args.device)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    policy.eval()
    term = env.unwrapped.command_manager.get_term("parkour")

    adapter = None
    ae_status = None
    if args.ae:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import LatentRecorder

        adapter = LatentRecorder(args.ae, args.checkpoint, "jump", args.device, args.record_latents)

    sweep_results = []
    sweep_case = 1
    control = None
    if not args.headless:
        import omni.ui as ui

        if args.jump_sweep:
            window = ui.Window("Jump Command Sweep", width=350, height=360 if adapter else 300, visible=True)
            with window.frame:
                with ui.VStack(spacing=6):
                    if adapter:
                        ae_status = ui.Label("Starting...", height=45, word_wrap=True)
                    title = ui.Label("Automatic 27-case sweep", height=30, word_wrap=True)
                    command_label = ui.Label("Waiting...", height=65, word_wrap=True)
                    result_label = ui.Label("No completed case yet.", height=120, word_wrap=True)
        else:
            train_ranges = {
                "height": (0.1, 0.3),
                "landing_x": (line_x + 0.3, line_x + 1.0),
                "landing_y": (-0.25, 0.25),
            }
            initial = {
                "height": 0.2,
                "landing_x": line_x + 0.65,
                "landing_y": 0.0,
            }
            control = {
                "revision": 0,
                "confirm_requested": False,
                "enter_down": False,
                "values": dict(initial),
                "extrapolated": (),
            }
            models = {}
            actual_labels = {}
            window = ui.Window("Jump Command Console", width=350, height=285, visible=True)

            def confirm_command():
                values = {name: model.as_float for name, model in models.items()}
                if not all(math.isfinite(value) for value in values.values()):
                    status.text = "Invalid input: values must be finite"
                    return
                if values["height"] <= 0:
                    status.text = "Invalid jump height: must be positive"
                    return
                control["values"] = values
                control["extrapolated"] = tuple(
                    name
                    for name, value in values.items()
                    if value < train_ranges[name][0] or value > train_ranges[name][1]
                )
                control["revision"] += 1
                extra = (
                    f' (extrapolation: {", ".join(control["extrapolated"])})'
                    if control["extrapolated"]
                    else ""
                )
                status.text = f'Queued #{control["revision"]}{extra}; resetting...'

            with window.frame:
                with ui.VStack(spacing=4):
                    ui.Label("JUMP", height=18, style={"font_size": 16})
                    if adapter:
                        ae_status = ui.Label("Starting...", height=20, word_wrap=True)
                    status = ui.Label("Applied #0", height=24, word_wrap=True)
                    ui.Separator(height=2)
                    field_specs = (
                        ("height", "Jump height (m)", initial["height"]),
                        ("landing_x", "Landing x (m)", initial["landing_x"]),
                        ("landing_y", "Landing y (m)", initial["landing_y"]),
                    )
                    for name, label, value in field_specs:
                        bounds = train_ranges[name]
                        with ui.VStack(height=42, spacing=0):
                            with ui.HStack(height=24, spacing=4):
                                ui.Label(label, width=112, alignment=ui.Alignment.LEFT_CENTER)
                                model = ui.SimpleFloatModel(value)
                                ui.FloatField(model=model, width=72)
                                models[name] = model
                                ui.Label(f"[{bounds[0]:.2f}, {bounds[1]:.2f}]", width=102)
                            actual_labels[name] = ui.Label(
                                "Actual: --", height=16, style={"color": 0xFFB8B8B8}
                            )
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

    def command_text(case_number):
        target = term.target_descriptor[0]
        distance = target[1].item() - term.cfg.front_leg_takeoff_line_x
        return (
            f"Case {case_number:02d}/27  height={target[0].item():.3f}\n"
            f"landing x/y={target[1].item():+.3f}/{target[2].item():+.3f}  "
            f"takeoff-line distance={distance:.3f}"
        )

    if args.jump_sweep:
        text = command_text(sweep_case)
        if not args.headless:
            command_label.text = text
        print("SWEEP_CMD " + text.replace("\n", " "), flush=True)

    def consume_completed_results():
        completed = []
        for batch in term.completed_evaluations:
            for index in range(len(batch["speed"])):
                completed.append({key: batch[key][index].tolist() for key in batch})
                target = batch["target"][index]
                touchdown = batch["touchdown_position"][index]
                result = (
                    f"target(h/x/y)={target[0].item():.3f}/{target[1].item():+.3f}/{target[2].item():+.3f}\n"
                    f"actual(h/x/y)={batch['peak_height'][index].item():.3f}/"
                    f"{touchdown[0].item():+.3f}/{touchdown[1].item():+.3f}\n"
                    f"error={batch['peak_height'][index].item() - target[0].item():+.3f}/"
                    f"{touchdown[0].item() - target[1].item():+.3f}/"
                    f"{touchdown[1].item() - target[2].item():+.3f}  "
                    f"success={int(batch['success'][index])}"
                )
                print("JUMP_RESULT " + result.replace("\n", " "), flush=True)
                if not args.headless:
                    if args.jump_sweep:
                        result_label.text = result
                    else:
                        actual_labels["height"].text = f"Actual peak: {batch['peak_height'][index].item():.3f} m"
                        actual_labels["landing_x"].text = f"Actual touchdown: {touchdown[0].item():+.3f} m"
                        actual_labels["landing_y"].text = f"Actual touchdown: {touchdown[1].item():+.3f} m"
        term.completed_evaluations.clear()
        return completed

    step = 0
    docked = False
    applied_revision = 0
    with torch.inference_mode():
        while args.steps == 0 or step < args.steps:
            if not launcher.app.is_running():
                break
            tick = time.monotonic()
            if not args.headless and not docked and step >= 2:
                if env.unwrapped._window is not None:
                    env.unwrapped._window.ui_window.visible = False
                for settings_title in ("Simulation Settings", "Simulation settings"):
                    settings_window = ui.Workspace.get_window(settings_title)
                    if settings_window:
                        settings_window.visible = False
                viewport = next(
                    (item for item in ui.Workspace.get_windows() if item.title.startswith("Viewport")), None
                )
                if viewport:
                    from omni.kit.viewport.actions.actions import toggle_grid_visibility
                    from omni.kit.viewport.utility import get_active_viewport

                    toggle_grid_visibility(get_active_viewport(), visible=False)
                    window.dock_in(viewport, ui.DockPosition.RIGHT, 0.30 if not args.jump_sweep else 0.25)
                    window.focus()
                    docked = True
                    print("JUMP_UI_DOCKED_RIGHT", viewport.title, flush=True)

            if not args.jump_sweep:
                if control["confirm_requested"]:
                    control["confirm_requested"] = False
                    confirm_command()
                if applied_revision != control["revision"]:
                    requested_revision = control["revision"]
                    values = control["values"]
                    term.command_schedule[0] = torch.tensor(
                        [values["height"], values["landing_x"], values["landing_y"], fixed_speed],
                        device=term.device,
                    )
                    term.command_schedule_index.zero_()
                    obs, _ = env.reset()
                    consume_completed_results()
                    applied_revision = requested_revision
                    extra = (
                        f' (extrapolation: {", ".join(control["extrapolated"])})'
                        if control["extrapolated"]
                        else ""
                    )
                    status.text = f"Applied #{applied_revision}{extra}; environment reset"
                    for label in actual_labels.values():
                        label.text = "Actual: --"
                    print(
                        f"JUMP_CMD_RESET revision={applied_revision} height={values['height']:.3f} "
                        f"landing_x={values['landing_x']:.3f} landing_y={values['landing_y']:.3f} "
                        f"speed={fixed_speed:.3f}",
                        flush=True,
                    )

            action = policy.act_inference(obs)
            phase = term.active.long() + ((term.active & term.air_seen & ~term.touchdown_seen).long())
            phase[term.touchdown_seen] = 3
            phase[term.locomotion_only] = 4
            if adapter:
                action = adapter(action, term.command, sweep_case - 1 if args.jump_sweep else applied_revision, phase)
                if not args.headless and step % 10 == 0:
                    ae_status.text = (
                        f"step={step}  |z|={adapter.last_norm:.3f}  "
                        f"action RMSE={adapter.last_error:.5f}"
                    )
            obs, _, _, _ = env.step(action)

            completed = consume_completed_results()
            if completed:
                sweep_results.extend(completed)
                if args.jump_sweep:
                    sweep_case = (sweep_case - 1 + len(completed)) % 27 + 1
                    text = command_text(sweep_case)
                    if not args.headless:
                        command_label.text = text
                    print("SWEEP_CMD " + text.replace("\n", " "), flush=True)

            if not args.headless and not args.jump_sweep and step % 5 == 0:
                peak = term.flight_peak_height[0].item()
                if term.ground_attempt[0] or term.air_seen[0]:
                    actual_labels["height"].text = f"Actual peak: {peak:.3f} m"
                if torch.isfinite(term.touchdown_position[0]).all():
                    actual_labels["landing_x"].text = (
                        f"Actual touchdown: {term.touchdown_position[0, 0].item():+.3f} m"
                    )
                    actual_labels["landing_y"].text = (
                        f"Actual touchdown: {term.touchdown_position[0, 1].item():+.3f} m"
                    )

            step += 1
            if not args.headless:
                time.sleep(max(0, env.unwrapped.step_dt - (time.monotonic() - tick)))
            if args.sweep_cycles and len(sweep_results) >= 27 * args.sweep_cycles:
                break

    if adapter:
        adapter.save(
            complete=(
                len(sweep_results) >= 27 * args.sweep_cycles
                if args.sweep_cycles
                else args.steps > 0 and step >= args.steps
            ),
            jump_results=sweep_results,
            requested_steps=args.steps,
        )
    print(f"JUMP_PLAY_OK steps={step} completed_cases={len(sweep_results)}", flush=True)
    env.close()
except Exception:
    import os
    import traceback

    traceback.print_exc()
    print("RUN_FAILED", file=sys.stderr, flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    launcher.app.close()
