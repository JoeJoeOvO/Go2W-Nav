"""Interactive Isaac Lab playback for single-terrain or shared Mixed Planners."""

import argparse
import signal
import sys
import time
import traceback
from collections import deque
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from go2w_nav.planner.config import DT, LEVELS, SPLITS
from go2w_nav.tasks.evaluation.replay import LABELS, WHEELS, ReplayTelemetry, catalog, make_environment, mixed_batches, policy


SHORT_LABELS = {
    "hf_pyramid_slope_inv": "Uphill", "hf_pyramid_slope": "Downhill",
    "high_platform": "Platform", "slanted_landing": "Tilt jump",
    "stepping_stones": "Stones", "double_bridge": "Bridge", "obstacle_field": "Pillars",
}


def default_root(root, mixed=None):
    outputs = root / "outputs/planner"
    parents = (outputs / "PPO", outputs)
    for parent in parents:
        for run in sorted(parent.glob("*_v*"), reverse=True):
            if (run / "single").is_dir():
                batches = mixed_batches(run)
                if (mixed is None and batches) or mixed in batches:
                    return run
    if mixed is None:
        for parent in parents:
            single = sorted(p for p in parent.glob("*_single16_*") if p.is_dir())
            if single:
                return single[-1]
    if mixed == 4096 and (root / "models/planner/v4").is_dir():
        return root / "models/planner/v4"
    return root / "models/planner/v3"


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use --output DIR for a trace, video or calibration run instead of the live panel.",
    )
    parser.add_argument("--root", type=Path, help="Directory of terrain folders or mixed<batch_size> folders")
    parser.add_argument("--checkpoint", "--resume", type=Path, help="Open a single-terrain checkpoint directly")
    parser.add_argument("--mixed", type=int, help="Use shared checkpoints from mixed<BATCH_SIZE> under --root")
    parser.add_argument("--terrain", choices=LABELS)
    parser.add_argument("--iteration", type=int, help="Initial checkpoint, defaults to latest available")
    parser.add_argument("--level", choices=range(LEVELS), type=int, default=5)
    parser.add_argument("--nav-level", choices=range(LEVELS), type=int, default=5)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--check", action="store_true", help="Validate the entire local catalog on CPU and exit")
    if "--check" not in sys.argv:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.checkpoint is not None:
        if args.root is not None or args.mixed is not None or args.iteration is not None:
            parser.error("Use --checkpoint alone or select a run with --root and --iteration")
        if not args.checkpoint.is_file():
            parser.error(f"Missing checkpoint {args.checkpoint}")
        import torch

        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        terrain = saved.get("config", {}).get("terrain")
        if saved.get("mixed16") or "terrain_configs" in saved or terrain not in LABELS:
            parser.error("Expected a single-terrain checkpoint. For Mixed use --root and --mixed")
        if args.terrain is not None and args.terrain != terrain:
            parser.error(f"Checkpoint belongs to {terrain}")
        args.terrain, args.iteration = terrain, saved["iteration"]
        args.checkpoint = args.checkpoint.resolve()
        args.root = args.checkpoint.parent
    args.terrain = args.terrain or "flat"
    if args.root is None:
        args.root = default_root(ROOT, args.mixed)
    args.root = args.root.resolve()
    # Archived instructions may still name a batch before the PPO directory move.
    if not args.root.exists() and args.root.parent == (ROOT / "outputs/planner").resolve():
        moved = args.root.parent / "PPO" / args.root.name
        if moved.is_dir():
            args.root = moved
    if not args.root.is_dir():
        parser.error(f"Missing directory {args.root}")
    if args.mixed is not None and not catalog(args.root, args.mixed)[args.terrain]:
        parser.error(f"No checkpoints found in {args.root}/mixed{args.mixed}")
    if args.checkpoint is None and args.iteration is not None:
        if args.iteration not in catalog(args.root, args.mixed)[args.terrain]:
            parser.error(f"No checkpoint at iteration {args.iteration} for {args.terrain}")
    return args


def replay_files(args, mixed=None):
    if args.checkpoint is None:
        return catalog(args.root, mixed)
    # An explicit file may come from a standalone run or be named last.pt.
    files = {name: {} for name in LABELS}
    if mixed is None:
        files[args.terrain][args.iteration] = args.checkpoint
    return files


def validate_catalog(args):
    failures = 0
    files = replay_files(args, args.mixed)
    for name, entries in files.items():
        if args.mixed is not None and name != args.terrain:
            continue
        valid = []
        for step, path in sorted(entries.items()):
            try:
                policy(path, name, step, args, args.mixed)
                valid.append(str(step))
            except Exception as exc:
                failures += 1
                print(f"{path}  {exc}", file=sys.stderr)
        label = name if args.mixed is None else f"Mixed {args.mixed} (16 terrains)"
        print(f"{label:24} {' '.join(valid) or 'pending'}")
    return int(failures != 0)


class ReplayPanel:
    """Consume UI actions only between full planner steps."""

    def __init__(self, env, args):
        import isaaclab.sim as sim
        import omni.ui as ui
        import omni.kit.app
        from omni.kit.viewport.utility import get_active_viewport, get_active_viewport_window
        from go2w_nav.tasks.evaluation.route_map import RouteMap
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        self.env, self.args = env, args
        self.episodes = 0
        self.last_restart = None
        # Isaac Lab 4.5 normally waits inside STOP until Play is pressed. In a standalone
        # viewer Play is hidden on STOP, so return control to the main loop instead.
        handler = getattr(env.env.sim, "_app_control_on_stop_handle", None)
        if handler is not None:
            handler.unsubscribe()
            env.env.sim._app_control_on_stop_handle = None
        self.name, self.step = args.terrain, None
        self.level, self.nav = args.level, args.nav_level
        self.mixed = args.mixed
        batches = mixed_batches(args.root)
        self.batch = args.mixed or (batches[0] if batches else 1024)
        self.refresh()
        self.telemetry = ReplayTelemetry(env.skills)
        self.route_map = RouteMap()
        self.map_image = ui.ByteImageProvider()
        self.open = True
        self.events = deque()
        self.model = None
        self.mode, self.camera, self.paused = "Mean", "Side", False
        self.marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/CurrentGoal",
            markers={"goal": sim.SphereCfg(
                radius=0.105, visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.03, 0.95, 0.23))
            )},
        ))
        # Hide the PhysX window once at startup so it can still be reopened from the viewport.
        settings = ui.Workspace.get_window("Simulation Settings")
        if settings is not None:
            settings.visible = False
        self.overlay = get_active_viewport_window().get_frame("go2w.planner.replay")
        self.select(args.terrain, args.iteration)
        self.compact = False
        self.overlay.set_build_fn(self.build)
        self.viewport_camera = ViewportCameraState("/OmniverseKit_Persp", get_active_viewport())
        self.last_frame = None
        self.frame_times = []
        # Kit renders once per 50 Hz skill step, including the four steps between decisions.
        self.frames = omni.kit.app.get_app().get_pre_update_event_stream().create_subscription_to_pop(
            self.on_frame, name="Go2W replay camera"
        )

    def refresh(self):
        self.single_files = replay_files(self.args)
        self.shared_files = replay_files(self.args, self.batch)
        self.files = self.shared_files if self.mixed is not None else self.single_files

    def select(self, name, iteration=None):
        self.name = name
        entries = self.files[name]
        self.step = max(entries, default=None) if iteration is None else iteration
        self.model = None
        self.note = "Preview only   /   No local checkpoint"
        if self.step is not None:
            try:
                self.model = policy(entries[self.step], name, self.step, self.args, self.mixed).to(self.env.device)
                target_set = getattr(self.model, "skill_set", "default")
                archive_jump = target_set != "gait3" and len(self.model.cmd_heads) == 3
                if target_set != self.env.skills.skill_set or archive_jump != self.env.skills.archive_jump:
                    self.env.skills.set_skill_set(target_set, archive_jump=archive_jump)
                    self.telemetry.close()
                    self.telemetry = ReplayTelemetry(self.env.skills)
                self.env.skills.set_gait_vx_max(self.model.gait_vx_max)
                self.env.skills.climb_vx_max = self.model.climb_vx_max
                self.note = "Ready"
                print("Loaded", entries[self.step], flush=True)
            except Exception as exc:
                self.model = None
                print(f"Could not load {name} {self.step}  {exc}", file=sys.stderr, flush=True)
                self.note = "Load failed   /   Refresh or choose another"
        self.reset()

    def reset(self):
        self.env.select(
            self.name, self.level, self.nav,
            self.model.replay_course if self.model is not None else None,
            self.model.replay_rewards[self.name] if self.model is not None else None,
        )
        self.paused = self.model is None
        self.last = "No completed episode"
        self.skill = "Waiting"
        self.reading = None
        self.draw(recenter=True)
        self.update_map(reset=True)

    def update_map(self, *, reset=False):
        if reset:
            self.route_map.reset(self.env)
        image = self.route_map.update(self.env)
        self.map_image.set_bytes_data(bytearray(image.tobytes()), list(image.size))

    def on_frame(self, event):
        from pxr import Gf

        # Pace individual frames instead of sleeping after a burst of five.
        now = time.monotonic()
        if self.last_frame is not None:
            delay = (1 / 30 if self.paused else DT) - (now - self.last_frame)
            if delay > 0:
                time.sleep(delay)
        self.last_frame = time.monotonic()
        if not self.env.env.sim.is_playing() or not self.env.robot.is_initialized:
            return
        if self.paused or self.camera not in ("Side", "Follow"):
            return
        root = self.env.robot.data.root_pos_w[0].tolist()
        # Smooth horizontal travel lightly and filter the motion of the suspension more.
        self.anchor = tuple(a + gain * (b - a) for a, b, gain in zip(self.anchor, root, (0.38, 0.28, 0.12)))
        eye = Gf.Vec3d(*(v + delta for v, delta in zip(self.anchor, self.eye_offset)))
        self.viewport_camera.set_position_world(eye, False)
        if len(self.frame_times) < 151:
            self.frame_times.append(time.monotonic())
            if len(self.frame_times) == 151:
                intervals = sorted(b - a for a, b in zip(self.frame_times, self.frame_times[1:]))
                print(f"Camera: {len(intervals)/sum(intervals):.1f} Hz, "
                      f"median {intervals[75]*1000:.1f} ms, p95 {intervals[142]*1000:.1f} ms", flush=True)

    def draw(self, *, recenter=False):
        env = self.env
        if recenter or self.goal_stage != int(env.course.stage[0]):
            self.goal_stage = int(env.course.stage[0])
            target = env.course.goal() + env.origin
            target[:, 2] += 0.12
            self.marker.visualize(translations=target)
        if not recenter:
            return
        self.anchor = env.robot.data.root_pos_w[0].tolist()
        x, y, z = self.anchor
        if self.camera == "Overview":
            x, y, z = env.origin[0].tolist()
            eye, look = [x + 8, y - 7, z + 11], [x + 8, y, z]
        elif self.camera == "Follow":
            eye, look = [x - 3, y - 1.1, z + 1.6], [x + 1.2, y, z]
        else:
            eye, look = [x - 0.65, y - 4.3, z + 1.0], [x + 0.95, y, z]
        self.eye_offset = tuple(e - a for e, a in zip(eye, self.anchor))
        env.env.sim.set_camera_view(eye, look)

    def build(self):
        import omni.ui as ui

        def title(text):
            ui.Label(text, height=15, style={"color": 0xFFC8B497, "font_size": 13})

        def button(text, action, value=None, selected=False, available=True, width=0):
            color = 0xFF956323 if selected else 0xFF453628 if available else 0xFF30271F
            ui.Button(
                text, height=20, width=width or ui.Fraction(1), enabled=available,
                tooltip=LABELS[value] if action == "terrain" else "",
                clicked_fn=partial(self.events.append, (action, value)),
                style={"Button": {"background_color": color, "border_radius": 4, "font_size": 13, "margin": 0, "padding": 0,
                                  "color": 0xFFFFFFFF if available else 0xFF83796B},
                       "Button:hovered": {"background_color": 0xFF815B37}},
            )

        def controls():
            with ui.VStack(height=0, spacing=2, width=ui.Percent(100)):
                with ui.HStack(height=20):
                    title("TERRAIN   /   " + self.args.split)
                    button("Refresh", "refresh", width=65)
                names = list(LABELS)
                for i in range(0, len(names), 4):
                    with ui.HStack(spacing=2, height=20):
                        for name in names[i:i + 4]:
                            label = SHORT_LABELS.get(name, LABELS[name])
                            button(label, "terrain", name, self.name == name)
                title("CHECKPOINT")
                steps = sorted(self.files[self.name])
                for start in range(0, len(steps), 5):
                    with ui.HStack(spacing=2, height=20):
                        for step in steps[start:start + 5]:
                            button(str(step), "step", step, self.step == step)
                title("TERRAIN   /   NAVIGATION")
                for key, prefix, current in (("level", "L", self.level), ("nav", "N", self.nav)):
                    with ui.HStack(spacing=2, height=20):
                        for level in range(LEVELS):
                            button(prefix + str(level), key, level, current == level)
                with ui.HStack(spacing=2, height=20):
                    for cam in ("Side", "Follow", "Overview", "Free"):
                        button(cam, "camera", cam, self.camera == cam)
                with ui.HStack(spacing=2, height=20):
                    for mode in ("Mean", "Sample"):
                        button(mode, "mode", mode, self.mode == mode)
                    button("Reset", "reset")
                    button("Play" if self.paused else "Pause", "pause", available=self.model is not None)
                ui.Spacer(height=3)

        def status():
            blue, green, muted = 0xFFFFC078, 0xFF9CE998, 0xFFB7A692

            def row(name, color, entries):
                with ui.HStack(height=15):
                    style = {"font_size": 13, "color": color}
                    ui.Label(name, width=64, style=style)
                    return [ui.Label(text, width=80, alignment=ui.Alignment.CENTER, style=style)
                            for text in entries]

            self.live = ui.Label(self.note, height=16, style={"font_size": 13})
            row("BODY", muted, ("Vx  m/s", "Vy  m/s", "Wz  rad/s"))
            self.cmd = row("CMD", blue, ("--",) * 3)
            self.actual = row("ACTUAL", green, ("--",) * 3)
            with ui.HStack(height=16, spacing=3):
                self.pose = ui.Label("Roll  --    Pitch  --", width=165, style={"font_size": 13})
                self.contacts = []
                for name in WHEELS:
                    with ui.ZStack(width=31):
                        self.contacts.append(ui.Rectangle(style={"border_radius": 3}))
                        ui.Label(name, alignment=ui.Alignment.CENTER,
                                 tooltip="Green when wheel contact force exceeds 1 N",
                                 style={"font_size": 12})
            self.details = ui.Label("", height=15, style={"font_size": 13, "color": blue})
            self.result = ui.Label(self.last, height=15, style={"font_size": 13})

        def content():
            with ui.VStack(width=304, spacing=2):
                ui.Spacer(height=4)
                with ui.HStack(height=20):
                    ui.Label("GLOBAL TRACK   /   16 x 6 m", style={"font_size": 14})
                    button("Close", "close", width=50)
                ui.ImageWithProvider(self.map_image, width=304, height=114,
                                     fill_policy=ui.IwpFillPolicy.IWP_STRETCH)
                with ui.HStack(height=16):
                    for label, color in (("Path", 0xFFFFEA54), ("Robot", 0xFF79D3FF),
                                         ("Target", 0xFF9AFA63), ("Next", 0xFFEFE7EF)):
                        ui.Label(label, style={"color": color, "font_size": 12})
                with ui.HStack(height=20, spacing=2):
                    button("Single", "model", None, self.mixed is None, any(self.single_files.values()))
                    button("Mixed", "model", self.batch, self.mixed is not None, any(self.shared_files.values()))
                    button("BPO", "model", available=False)
                group = f"Mixed {self.mixed}" if self.mixed else "Single"
                suffix = str(self.step) if self.model is not None else "Preview"
                title(f"{LABELS[self.name]}   /   {group}   /   {suffix}   /   L{self.level} N{self.nav}")
                status()
                if self.compact or len(self.files[self.name]) > 10:
                    with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF,
                                           style={"ScrollingFrame": {"background_color": 0x00000000}}):
                        controls()
                else:
                    controls()
                    ui.Spacer()
                ui.Spacer(height=3)

        with ui.HStack():
            ui.Spacer()
            with ui.VStack(width=324):
                ui.Spacer(height=34)
                with ui.ZStack():
                    ui.Rectangle(style={"background_color": 0xF2231910, "border_radius": 8})
                    with ui.HStack():
                        ui.Spacer(width=10)
                        content()
                        ui.Spacer(width=10)
                ui.Spacer(height=10)
            ui.Spacer(width=12)

    def process_events(self):
        if not self.events:
            return
        while self.events:
            action, value = self.events.popleft()
            if action == "close":
                self.open = False
                return
            if action == "terrain":
                if self.mixed is not None and self.model is not None:
                    self.name = value
                    self.reset()
                else:
                    self.select(value, self.step if self.step in self.files[value] else None)
            elif action == "model":
                self.mixed = value
                self.files = self.shared_files if value is not None else self.single_files
                self.select(self.name, self.step if self.step in self.files[self.name] else None)
            elif action == "step":
                self.select(self.name, value)
            elif action == "refresh":
                self.refresh()
                if self.model is None:
                    self.select(self.name)
            elif action == "camera":
                self.camera = value
                if value != "Free":
                    self.draw(recenter=True)
            elif action == "pause":
                if self.model is not None:
                    self.paused = not self.paused
            else:
                if action in ("level", "nav", "mode"):
                    setattr(self, action, value)
                self.reset()
        self.overlay.rebuild()

    def recover(self):
        """Reinitialize invalidated PhysX views outside the timeline callback."""
        now = time.monotonic()
        if self.last_restart is not None and now - self.last_restart < 2.0:
            raise RuntimeError("Simulation stopped again immediately after a reset")
        self.last_restart = now
        print(f"Timeline stopped at episode {self.episodes} on {self.name}. Reinitializing physics.", flush=True)
        paused = self.paused
        self.paused = True
        self.env.env.sim.reset()
        self.reset()
        self.paused = paused or self.model is None
        self.last = "Simulation restarted   /   New episode"
        self.overlay.rebuild()

    def update_status(self):
        env = self.env
        stage = int(env.course.stage[0]) + 1
        total = int(env.course.counts[env.course.tile[0]])
        prefix = ("II  " if self.paused else "") + self.skill
        self.live.text = (f"{prefix}    Gate {stage}/{total}    {int(env.steps[0])*DT:.1f} s"
                          if self.model is not None else self.note)
        if self.reading is None:
            cmd = actual = [None] * 3
            contacts = [False] * 4
            score, detail = 0, ""
            self.pose.text = "Roll  --    Pitch  --"
        else:
            cmd, actual, roll, pitch, contacts, score, detail = self.reading
            self.pose.text = f"Roll {roll:+.1f}°    Pitch {pitch:+.1f}°"
        for label, value in zip(self.cmd + self.actual, cmd + actual):
            label.text = "--" if value is None else f"{value:+.2f}"
        for indicator, contact in zip(self.contacts, contacts):
            indicator.style = {"background_color": 0xFF477940 if contact else 0xFF453628, "border_radius": 3}
        self.details.text = detail
        self.result.text = f"Return {score:+.2f}      {self.last}"

    def tick(self):
        self.process_events()
        # Avoid an invisible scrollbar gutter shifting the lower rows to the left.
        compact = 0 < self.overlay.computed_height < 650
        if compact != self.compact:
            self.compact = compact
            self.overlay.rebuild()
        if not self.open:
            return
        env = self.env
        if self.paused:
            env.env.sim.render()
        else:
            allowed = env.skills.allowed()[:, :len(self.model.cmd_heads)]
            act = self.model.sample(env.observe(), allowed, deterministic=self.mode == "Mean")
            _, info, _ = env.step(act["skill"], act["command"])
            if getattr(self.model, "skill_set", "default") == "gait3":
                self.skill = ("Roll", "Trot", "Bound", "Climb")[int(act["skill"][0])]
            else:
                self.skill = ("Gait", "Climb", "Jump")[int(act["skill"][0])]
                if self.skill == "Gait":
                    self.skill += " / " + ("Roll", "Trot", "Bound")[int(info["gait_mode"][0])]
            done = bool(info["done"][0])
            # The environment has already reset on done. Never mix data across episodes.
            self.reading = None if done else self.telemetry.read(env)
            if done:
                self.skill = "Waiting"
                self.episodes += 1
                cause = next(k for k in ("won", "pit", "fall", "outside", "timeout") if info[k][0])
                self.last = f"Last   {cause.upper()}   {info['returns'][0].item():.2f}"
                print(f"Episode {self.episodes} {self.name} L{self.level} N{self.nav} {self.last}", flush=True)
            self.draw(recenter=done)
            self.update_map(reset=done)
        if hasattr(self, "live"):
            self.update_status()


def main():
    # Keep the non-interactive trace, recording and calibration interface.
    flags = {arg.partition("=")[0] for arg in sys.argv[1:]}
    if flags & {"--output", "--headless", "--video", "--calibrate"}:
        from go2w_nav.algorithms.hybrid_ppo.cli import main as run_trace

        return run_trace(play=True)
    args = arguments()
    print("Run directory", args.root, flush=True)
    if args.check:
        return validate_catalog(args)
    from isaaclab.app import AppLauncher

    if args.headless:
        raise SystemExit("The replay panel requires the Isaac Lab GUI. Use --check for CPU validation.")
    launcher = AppLauncher(args)
    app = launcher.app
    # AppLauncher normally calls app.close() directly on SIGTERM, bypassing
    # the replay loop and leaving the same shutdown log as a window close.
    terminate = signal.getsignal(signal.SIGTERM)
    if callable(terminate):
        def log_termination(signum, frame):
            print("Replay exit requested by external SIGTERM", flush=True)
            terminate(signum, frame)

        signal.signal(signal.SIGTERM, log_termination)
    env = panel = None
    try:
        import torch

        env = make_environment(args)
        with torch.no_grad():
            panel = ReplayPanel(env, args)
            print("Replay ready", panel.name, panel.step, panel.note, flush=True)
            while app.is_running() and panel.open:
                sim = env.env.sim
                if sim.is_stopped():
                    panel.recover()
                    continue
                try:
                    panel.tick()
                except Exception as exc:  # PhysX also raises plain Exception on an invalid view.
                    if not app.is_running() or not panel.open:
                        break
                    if not sim.is_stopped():
                        raise
                    print(f"Interrupted physics step: {exc}", flush=True)
                    panel.recover()
            reason = "panel Close" if not panel.open else "Isaac app or stage closed"
            print(f"Replay exit after {panel.episodes} episodes: {reason}", flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if panel is not None:
            panel.frames.unsubscribe()
            panel.telemetry.close()
            panel.overlay.clear()
        if env is not None:
            env.env.close()
        app.close()


if __name__ == "__main__":
    sys.exit(main())
