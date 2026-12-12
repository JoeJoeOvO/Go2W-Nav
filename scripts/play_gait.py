"""Interactive command console or automatic sweep for the trained Gait."""
import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--seconds', type=float, default=6)
parser.add_argument('--ae', type=Path)
parser.add_argument('--record-latents', type=Path)
parser.add_argument('--combinations', action='store_true')
parser.add_argument('--cycles', type=int, default=0, help='0 repeats indefinitely')
parser.add_argument('--sweep', action='store_true', help='Use the automatic command sweep instead of the UI console')
parser.add_argument('--small-scene-buffers', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.seconds <= 0 or not args.checkpoint.is_file():
    parser.error('Provide an existing checkpoint and positive case duration')
sweep_mode = args.sweep or args.headless
launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import torch
    import isaaclab.sim as sim_utils
    if not args.headless:
        import omni.ui as ui
    from isaaclab.terrains import TerrainImporter
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.terrain_free_loco.evaluation.playback_endings import PlaybackEndings
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper

    class GrayFlatTerrainImporter(TerrainImporter):
        """Large matte-gray collision box matching the skill playback scenes."""

        def import_ground_plane(self, name, size=None):
            import trimesh

            del size
            mesh = trimesh.creation.box(extents=(60.0, 60.0, 1.0))
            mesh.apply_translation((0.0, 0.0, -0.5))
            self.import_mesh(name, mesh)

    cfg, agent = configs('Go2W-Nav-Gait-v0', play=True)
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.episode_length_s = 3600
    # Track the robot every rendered frame from a fixed rear-right offset.
    cfg.viewer.eye = (-2.4, -2.0, 1.25)
    cfg.viewer.lookat = (0.3, 0.0, 0.35)
    cfg.viewer.origin_type = 'asset_root'
    cfg.viewer.asset_name = 'robot'
    cfg.viewer.env_index = 0
    cfg.scene.terrain.class_type = GrayFlatTerrainImporter
    cfg.scene.terrain.terrain_type = 'plane'
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.45, 0.45, 0.45),
        roughness=0.8,
        metallic=0.0,
    )
    cfg.commands.base_velocity.allow_manual_command_extrapolation = True
    if args.small_scene_buffers:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import configure_small_scene
        configure_small_scene(cfg)
    env = RslRlVecEnvWrapper(gym.make('Go2W-Nav-Gait-v0', cfg=cfg), clip_actions=agent.clip_actions)
    if not args.headless and env.unwrapped._window is not None:
        env.unwrapped._window.ui_window.visible = False
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if state['task'] != 'Go2W-Nav-Gait-v0':
        raise ValueError('Expected a Gait checkpoint')
    obs = env.get_observations()
    params = dict(state['cfg']['policy']); params.pop('class_name')
    policy = ActorCritic(obs, state['cfg']['obs_groups'], env.num_actions, **params).to(args.device)
    policy.load_state_dict(state['model_state_dict']); policy.eval()
    term = env.unwrapped.command_manager.get_term('base_velocity')
    command_cfg = term.cfg
    cases = []
    presets = {'rolling':(0,0,0), 'trot':(.5,0,0), 'bound':(0,0,.5)}
    def points(bounds, count):
        lower, upper = bounds
        if count == 1:
            return ((lower + upper) / 2,)
        return tuple(lower + (upper - lower) * index / (count - 1) for index in range(count))
    default_height = sum(command_cfg.body_height) / 2
    default_frequency = sum(command_cfg.frequency) / 2
    default_swing = sum(command_cfg.footswing_height) / 2
    def add(name, gait='rolling', **changes):
        c = [0,0,0,default_height,default_frequency,*presets[gait],
             1 if gait=='rolling' else command_cfg.gait_duration,
             0 if gait=='rolling' else default_swing,0,0]
        fields = {'vx':0,'vy':1,'yaw':2,'height':3,'frequency':4,'swing':9,'roll':10,'pitch':11}
        for key,value in changes.items():c[fields[key]]=value
        cases.append((name,c))
    add('Standing neutral')
    for gait in presets:
        for vx in points(command_cfg.lin_vel_x, 5):add(f'{gait}: vx={vx:.2f}',gait,vx=vx)
        for vy in points(command_cfg.lin_vel_y, 5):add(f'{gait}: vy={vy:.2f}',gait,vy=vy)
        for yaw in points(command_cfg.ang_vel_z, 5):add(f'{gait}: yaw={yaw:.2f}',gait,yaw=yaw)
    for height in points(command_cfg.body_height, 5):
        add(f'Standing height={height:.2f}',height=height)
    for axis, bounds in (('roll', command_cfg.body_roll), ('pitch', command_cfg.body_pitch)):
        for angle in points(bounds, 5):
            add(f'Standing {axis}={math.degrees(angle):.1f} deg',**{axis:angle})
    reference_vx = min(max(0.5, command_cfg.lin_vel_x[0]), command_cfg.lin_vel_x[1])
    for gait in ('trot','bound'):
        for frequency in points(command_cfg.frequency, 3):
            add(f'{gait}: frequency={frequency:.2f}',gait,vx=reference_vx,frequency=frequency)
        for swing in points(command_cfg.footswing_height, 3):
            add(f'{gait}: swing={swing:.2f}',gait,vx=reference_vx,swing=swing)
    if args.combinations:
        vx_upper = max(0.0, command_cfg.lin_vel_x[1])
        vy_extent = min(abs(command_cfg.lin_vel_y[0]), abs(command_cfg.lin_vel_y[1]))
        yaw_extent = min(abs(command_cfg.ang_vel_z[0]), abs(command_cfg.ang_vel_z[1]))
        height_extent = (command_cfg.body_height[1] - command_cfg.body_height[0]) / 2
        roll_extent = min(abs(command_cfg.body_roll[0]), abs(command_cfg.body_roll[1]))
        pitch_extent = min(abs(command_cfg.body_pitch[0]), abs(command_cfg.body_pitch[1]))
        for gait in presets:
            for vx in (0.5 * vx_upper, vx_upper):
                for yaw in (-0.5 * yaw_extent, 0.5 * yaw_extent):
                    for pose in (-1, 0, 1):
                        add(f'Combined {gait} vx={vx} yaw={yaw} pose={pose}', gait,
                            vx=vx, vy=0.5*vy_extent*pose, yaw=yaw,
                            height=default_height+0.5*height_extent*pose,
                            roll=0.5*roll_extent*pose, pitch=-0.5*pitch_extent*pose)
    adapter = None
    if args.ae:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import LatentRecorder
        adapter=LatentRecorder(args.ae,args.checkpoint,'gait',args.device,args.record_latents)
    elif args.record_latents:
        raise ValueError('--record-latents requires --ae')
    endings = PlaybackEndings()
    control = None
    actual = None
    actual_labels = {}
    if not args.headless and sweep_mode:
        window = ui.Window('Gait Command Sweep', width=360, height=420)
        with window.frame:
            with ui.VStack(spacing=10):
                ui.Label('Automatic training-range sweep', word_wrap=True)
                title=ui.Label('',height=45,word_wrap=True)
                command=ui.Label('',height=90,word_wrap=True)
                actual=ui.Label('',height=80,word_wrap=True)
                ending_label = ui.Label(endings.label(), height=42, word_wrap=True)
                ui.Label(f'{args.seconds} s per case; {len(cases)} cases.', word_wrap=True)
    elif not args.headless:
        window = ui.Window('Gait Command Console', width=360, height=660)
        control = {
            'gait': 'rolling',
            'revision': 0,
            'confirm_requested': False,
            'extrapolated': (),
            'command': [0, 0, 0, default_height, default_frequency, *presets['rolling'], 1, 0, 0, 0],
        }
        models = {}
        gait_buttons = {}
        field_specs = (
            ('vx', 'Linear vx (m/s)', 0.0, command_cfg.lin_vel_x),
            ('vy', 'Linear vy (m/s)', 0.0, command_cfg.lin_vel_y),
            ('yaw', 'Yaw rate (rad/s)', 0.0, command_cfg.ang_vel_z),
            ('height', 'Height (m)', default_height, command_cfg.body_height),
            ('pitch', 'Pitch (deg)', 0.0, tuple(math.degrees(v) for v in command_cfg.body_pitch)),
            ('roll', 'Roll (deg)', 0.0, tuple(math.degrees(v) for v in command_cfg.body_roll)),
            ('frequency', 'Frequency (Hz)', default_frequency, command_cfg.frequency),
            ('clearance', 'Clearance (m)', 0.0, command_cfg.footswing_height),
        )
        limits = {name: bounds for name, _, _, bounds in field_specs}

        def select_gait(name):
            previous = control['gait']
            control['gait'] = name
            for button_name, button in gait_buttons.items():
                button.selected = button_name == name
            if name == 'rolling':
                models['clearance'].set_value(0.0)
            elif previous == 'rolling' and abs(models['clearance'].as_float) < 1e-6:
                models['clearance'].set_value(default_swing)
            status.text = f'Selected {name}'

        def confirm_command():
            values = {name: model.as_float for name, model in models.items()}
            for name, value in values.items():
                if not math.isfinite(value):
                    status.text = f'Invalid {name}: value must be finite'
                    return
            gait = control['gait']
            if values['height'] <= 0:
                status.text = 'Invalid height: value must be positive'
                return
            if values['frequency'] < 0 or values['clearance'] < 0:
                status.text = 'Frequency and clearance must be non-negative'
                return
            if gait != 'rolling' and values['frequency'] == 0:
                status.text = 'Trot/Bound require frequency > 0'
                return
            if gait == 'rolling' and abs(values['clearance']) > 1e-6:
                status.text = 'Rolling requires clearance=0. Select Trot/Bound or enter 0.'
                return
            control['extrapolated'] = tuple(
                name for name, value in values.items() if value < limits[name][0] or value > limits[name][1]
            )
            phase = presets[gait]
            control['command'] = [
                values['vx'], values['vy'], values['yaw'], values['height'], values['frequency'], *phase,
                1 if gait == 'rolling' else command_cfg.gait_duration,
                values['clearance'], math.radians(values['roll']), math.radians(values['pitch']),
            ]
            control['revision'] += 1
            extra = f' (extrapolation: {", ".join(control["extrapolated"])})' if control['extrapolated'] else ''
            status.text = f'Queued #{control["revision"]}: {gait}{extra}'

        with window.frame:
            with ui.VStack(spacing=4):
                ui.Label('GAIT', height=18, style={'font_size': 16})
                with ui.HStack(height=30, spacing=4):
                    for gait in presets:
                        button = ui.Button(gait.title(), selected=gait == 'rolling')
                        button.set_clicked_fn(lambda name=gait: select_gait(name))
                        gait_buttons[gait] = button
                status = ui.Label('Selected rolling', height=22, word_wrap=True)
                ending_label = ui.Label(endings.label(), height=42, word_wrap=True)
                ui.Separator(height=2)
                for name, label, initial, bounds in field_specs:
                    with ui.VStack(height=39, spacing=0):
                        with ui.HStack(height=23, spacing=4):
                            ui.Label(label, width=116, alignment=ui.Alignment.LEFT_CENTER)
                            model = ui.SimpleFloatModel(initial)
                            ui.FloatField(model=model, width=72)
                            models[name] = model
                            ui.Label(f'[{bounds[0]:.2f}, {bounds[1]:.2f}]', width=92)
                        actual_labels[name] = ui.Label('Actual: --', height=15, style={'color': 0xFFB8B8B8})
                ui.Button('CONFIRM  /  ENTER', height=32, clicked_fn=confirm_command)

        def window_pressed_key(key_index, key_flags, key_down):
            import carb.input
            key_mod = key_flags & ~ui.Widget.FLAG_WANT_CAPTURE_KEYBOARD
            key = carb.input.KeyboardInput(key_index)
            if key_down and key_mod == 0 and key in (
                carb.input.KeyboardInput.ENTER, carb.input.KeyboardInput.NUMPAD_ENTER
            ):
                # The FloatField commits its edit after this window callback.
                # Defer reading every model until the next simulation/UI frame.
                control['confirm_requested'] = True

        window.set_key_pressed_fn(window_pressed_key)

    def try_dock_panel():
        if env.unwrapped._window is not None:
            env.unwrapped._window.ui_window.visible = False
        for settings_title in ('Simulation Settings', 'Simulation settings'):
            settings_window = ui.Workspace.get_window(settings_title)
            if settings_window:
                settings_window.visible = False
        viewport = next((w for w in ui.Workspace.get_windows() if w.title.startswith('Viewport')), None)
        if viewport:
            from omni.kit.viewport.actions.actions import toggle_grid_visibility
            from omni.kit.viewport.utility import get_active_viewport

            toggle_grid_visibility(get_active_viewport(), visible=False)
            window.dock_in(viewport, ui.DockPosition.RIGHT, 0.33 if not sweep_mode else 0.25)
            window.focus()
            print('GAIT_UI_DOCKED_RIGHT', viewport.title, flush=True)
            return True
        return False

    step=0;case=-1;docked=False
    steps_per_case=max(1,round(args.seconds/env.unwrapped.step_dt))
    applied_revision = -1
    last_valid_command = list(control['command']) if not sweep_mode else None
    previous_contacts = None
    last_touchdown_steps = [None] * 4
    measured_frequency = 0.0
    previous_phase = None
    cycle_clearance_peak = 0.0
    measured_clearance = 0.0
    with torch.inference_mode():
        while launcher.app.is_running() and (
            not sweep_mode or args.cycles == 0 or step < args.cycles*len(cases)*steps_per_case
        ):
            start=time.monotonic()
            if not args.headless and not docked and step >= 2:
                docked = try_dock_panel()
            if sweep_mode:
                index=(step//steps_per_case)%len(cases)
                if index!=case:
                    case=index
                    name,cmd=cases[case]
                    if not args.headless:
                        title.text=f'{case+1}/{len(cases)}  {name}'
                        command.text=f'CMD vx/vy/yaw: {cmd[0]:+.2f} / {cmd[1]:+.2f} / {cmd[2]:+.2f}\nheight={cmd[3]:.2f}  frequency={cmd[4]:.1f}  swing={cmd[9]:.2f}\nroll/pitch={math.degrees(cmd[10]):+.1f} / {math.degrees(cmd[11]):+.1f} deg'
                    print('GAIT_CMD',case+1,name,cmd,flush=True)
                active_command = cases[case][1]
                adapter_index = case
            else:
                if control['confirm_requested']:
                    control['confirm_requested'] = False
                    confirm_command()
                active_command = control['command']
                adapter_index = 0
                if applied_revision != control['revision']:
                    applied_revision = control['revision']
                    gait = control['gait']
                    previous_contacts = None
                    last_touchdown_steps = [None] * 4
                    measured_frequency = 0.0
                    previous_phase = None
                    cycle_clearance_peak = 0.0
                    measured_clearance = 0.0
                    extra = f' (extrapolation: {", ".join(control["extrapolated"])})' if control['extrapolated'] else ''
                    status.text = f'Applied #{applied_revision}: {gait}{extra}'
                    print('GAIT_CMD_CONFIRMED', applied_revision, gait, active_command, flush=True)
            try:
                term.set_command(active_command)
            except ValueError as error:
                if sweep_mode:
                    raise
                control['command'] = list(last_valid_command)
                term.set_command(last_valid_command)
                status.text = f'Rejected #{applied_revision}: {error}'
                print('GAIT_CMD_REJECTED', applied_revision, str(error), flush=True)
            else:
                if not sweep_mode:
                    last_valid_command = list(active_command)
            obs=env.get_observations()
            action=policy.act_inference(obs)
            if adapter:action=adapter(action,term.command,adapter_index)
            obs,_,done,_=env.step(action)
            ended = endings.record(done, env.unwrapped.termination_manager)
            if ended and not args.headless:
                ending_label.text = endings.label()
            if not sweep_mode:
                contact_forces = term.sensor.data.net_forces_w[0, term.sensor_body_ids]
                contacts = (contact_forces.norm(dim=-1) > 1.0).tolist()
                if previous_contacts is not None:
                    frequency_samples = []
                    for foot_index, (contact, was_contact) in enumerate(zip(contacts, previous_contacts)):
                        if contact and not was_contact:
                            last_step = last_touchdown_steps[foot_index]
                            if last_step is not None:
                                period = (step - last_step) * env.unwrapped.step_dt
                                if period > 0.1:
                                    frequency_samples.append(1.0 / period)
                            last_touchdown_steps[foot_index] = step
                    if frequency_samples:
                        sample = sum(frequency_samples) / len(frequency_samples)
                        measured_frequency = sample if measured_frequency == 0 else 0.8 * measured_frequency + 0.2 * sample
                previous_contacts = contacts
                ground_z = env.unwrapped.scene.env_origins[0, 2]
                foot_center_z = term.robot.data.body_pos_w[0, term.foot_body_ids, 2]
                instantaneous_clearance = (
                    foot_center_z - ground_z - command_cfg.wheel_radius
                ).clamp_min(0).max().item()
                phase = term.phase[0].item()
                if previous_phase is not None and phase < previous_phase:
                    measured_clearance = cycle_clearance_peak
                    cycle_clearance_peak = instantaneous_clearance
                else:
                    cycle_clearance_peak = max(cycle_clearance_peak, instantaneous_clearance)
                    if measured_clearance == 0:
                        measured_clearance = cycle_clearance_peak
                previous_phase = phase
                if ended:
                    previous_contacts = None
                    last_touchdown_steps = [None] * 4
                    previous_phase = None
                    cycle_clearance_peak = 0.0
            if not args.headless and step%10==0:
                data=term.robot.data;g=data.projected_gravity_b[0]
                roll=math.degrees(torch.atan2(-g[1],-g[2]).item())
                pitch=math.degrees(torch.asin(g[0].clamp(-1,1)).item())
                v=data.root_lin_vel_b[0];w=data.root_ang_vel_b[0,2].item()
                h=(data.root_pos_w[0,2]-env.unwrapped.scene.env_origins[0,2]).item()
                if sweep_mode:
                    actual.text=f'ACT vx/vy/yaw: {v[0].item():+.2f} / {v[1].item():+.2f} / {w:+.2f}\nheight={h:.3f}  roll/pitch={roll:+.1f} / {pitch:+.1f} deg'
                else:
                    values = {
                        'vx': v[0].item(), 'vy': v[1].item(), 'yaw': w, 'height': h,
                        'pitch': pitch, 'roll': roll,
                        'frequency': measured_frequency,
                        'clearance': measured_clearance,
                    }
                    for name, value in values.items():
                        suffix = ' peak' if name == 'clearance' else ''
                        actual_labels[name].text = f'Actual{suffix}: {value:+.3f}'
            step+=1
            if not args.headless:time.sleep(max(0,env.unwrapped.step_dt-(time.monotonic()-start)))
    if adapter:
        adapter.save(complete=sweep_mode and args.cycles>0 and step>=args.cycles*len(cases)*steps_per_case,
                     cases=[{'name':n,'command':c} for n,c in cases] if sweep_mode else [], **endings.metadata())
    print(f'GAIT_PLAY_OK mode={"sweep" if sweep_mode else "console"} steps={step} {endings.summary()}',flush=True)
    env.close()
except Exception:
    import traceback,os
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    launcher.app.close()
