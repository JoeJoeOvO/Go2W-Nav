"""Preview the shared collection configuration: Gait -> Jump or Climb."""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--skill', choices=['jump', 'climb'], default='jump')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--steps', type=int, default=100000)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    from go2w_nav.terrain_free_loco.datasets.skill_handoff import handoff_config, gait_observations, SkillHandoff
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.common.skill_components.unitree_actuators import UnitreeActuatorCfg, UnitreeActuator
    torch.set_num_threads(4)
    cfg, agent, line = handoff_config(args.skill, 1, args.device, args.seed)
    cfg.sim.physx.gpu_max_rigid_contact_count = 2**20
    cfg.sim.physx.gpu_max_rigid_patch_count = 2**17
    if args.skill == 'jump':
        cfg.commands.parkour.debug_vis = not args.headless
    for motor in cfg.scene.robot.actuators.values():
        assert isinstance(motor, UnitreeActuatorCfg) and (motor.min_delay, motor.max_delay) == (1, 4)
    root = Path(__file__).resolve().parents[1]
    def checkpoint(skill):
        return torch.load(root / 'outputs/sota_model' / skill / {'jump':'model_006000.pt','gait':'model_005000.pt','climb':'model_004500.pt'}[skill], map_location='cpu', weights_only=False)
    gs, ss = checkpoint('gait'), checkpoint(args.skill)
    assert gs['cfg'].get('clip_actions') == ss['cfg'].get('clip_actions')
    env = RslRlVecEnvWrapper(gym.make(f'Go2W-Nav-{args.skill.title()}-v0', cfg=cfg), clip_actions=ss['cfg'].get('clip_actions'))
    base = env.unwrapped
    for motor in base.scene['robot'].actuators.values():
        assert isinstance(motor, UnitreeActuator)
    def load(state, obs):
        pc = dict(state['cfg']['policy']); pc.pop('class_name')
        p = ActorCritic(obs, state['cfg']['obs_groups'], env.num_actions, **pc).to(args.device)
        p.load_state_dict(state['model_state_dict'], strict=True)
        return p.eval().requires_grad_(False)
    obs = env.get_observations()
    controller = SkillHandoff(env, args.skill, line, load(gs, gait_observations(obs)), load(ss, obs))
    obs = env.get_observations()
    if not args.headless:
        import omni.ui as ui
        if base._window is not None: base._window.ui_window.visible = False
        window = ui.Window('Gait to specialist collection preview', width=460, height=200)
        with window.frame: label = ui.Label('', word_wrap=True)
        marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/Visuals/HandoffLine', markers={'line':sim_utils.CuboidCfg(size=(.025, 2., .015), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0., .8, 1.)))}))
    print(f'APPROACH gait={base.command_manager.get_term("gait_velocity").category.tolist()} command={base.command_manager.get_command("gait_velocity").tolist()}', flush=True)
    print(f'HANDOFF_READY skill={args.skill} root_x_line={line:.4f} UnitreeActuator verified', flush=True)
    previous = False
    with torch.inference_mode():
        for step in range(args.steps):
            if not launcher.app.is_running(): break
            tick = time.monotonic()
            actions = controller.act(obs)
            active = bool(controller.active[0])
            if active and not previous: print(f'HANDOFF step={step} destination={args.skill}', flush=True)
            previous = active
            if not torch.isfinite(actions).all(): raise ValueError('Nonfinite expert actions')
            if not args.headless:
                xyz = base.scene['robot'].data.root_pos_w[0].cpu().numpy()
                base.sim.set_camera_view(eye=xyz+np.array([-2.5,-3.,1.6]), target=xyz)
                pos = base.scene.env_origins.clone(); pos[:,0] += line; pos[:,2] += .02
                marker.visualize(translations=pos)
                gait_term = base.command_manager.get_term('gait_velocity')
                gait_name = ('rolling','trot','bound')[int(gait_term.category[0])]
                height = float(gait_term.command[0,3])
                label.text = f"Controller: {args.skill.upper() if active else 'GAIT ('+gait_name+')'}\nCyan line: takeover at root x = {line:.3f} m\nNo reset at takeover | Original SOTA actions\nApproach: {gait_name} | body height {height:.3f} m\n"
                if args.skill == 'jump':
                    term = base.command_manager.get_term('parkour')
                    label.text += f'Target (height, x, y): {term.target_descriptor[0].tolist()}\nJump active: {bool(term.active[0])}'
            obs, _, done, _ = env.step(actions)
            if done.any():
                print(f'EPISODE_END step={step} terms={ {name:base.termination_manager.get_term(name).tolist() for name in base.termination_manager.active_terms} }', flush=True)
                controller.reset(done.nonzero().flatten())
                obs = env.get_observations(); previous = False
            if not args.headless: time.sleep(max(0., base.step_dt - (time.monotonic()-tick)))
    env.close()
except Exception:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    raise
finally:
    launcher.app.close()
