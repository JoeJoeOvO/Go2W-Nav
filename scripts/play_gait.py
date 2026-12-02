"""Interactive, real-time command sweep for the trained pose-conditioned Gait."""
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
parser.add_argument('--small-scene-buffers', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.seconds <= 0 or not args.checkpoint.is_file():
    parser.error('Provide an existing checkpoint and positive case duration')
launcher = AppLauncher(args)
try:
    import gymnasium as gym
    import torch
    if not args.headless:
        import omni.ui as ui
    from go2w_nav.terrain_free_loco.tasks import configs
    from go2w_nav.common.rl.modules import ActorCritic
    from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper
    cfg, agent = configs('Go2W-Nav-Gait-v0', play=True)
    cfg.scene.num_envs = 1
    cfg.sim.device = args.device
    cfg.episode_length_s = 3600
    cfg.viewer.eye = (3, 3, 2)
    cfg.viewer.lookat = (0, 0, 0.3)
    cfg.viewer.origin_type = 'asset_root'
    cfg.viewer.asset_name = 'robot'
    cfg.viewer.env_index = 0
    if args.small_scene_buffers:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import configure_small_scene
        configure_small_scene(cfg)
    env = RslRlVecEnvWrapper(gym.make('Go2W-Nav-Gait-v0', cfg=cfg), clip_actions=agent.clip_actions)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if state['task'] != 'Go2W-Nav-Gait-v0':
        raise ValueError('Expected a Gait checkpoint')
    obs = env.get_observations()
    params = dict(state['cfg']['policy']); params.pop('class_name')
    policy = ActorCritic(obs, state['cfg']['obs_groups'], env.num_actions, **params).to(args.device)
    policy.load_state_dict(state['model_state_dict']); policy.eval()
    term = env.unwrapped.command_manager.get_term('base_velocity')
    cases = []
    presets = {'rolling':(0,0,0), 'trot':(.5,0,0), 'bound':(0,0,.5)}
    def add(name, gait='rolling', **changes):
        c = [0,0,0,.34,2.5,*presets[gait],1 if gait=='rolling' else .5,0 if gait=='rolling' else .06,0,0]
        fields = {'vx':0,'vy':1,'yaw':2,'height':3,'frequency':4,'swing':9,'roll':10,'pitch':11}
        for key,value in changes.items():c[fields[key]]=value
        cases.append((name,c))
    add('Standing neutral')
    for gait in presets:
        for vx in (-1,-.5,.5,1):add(f'{gait}: vx={vx}',gait,vx=vx)
        for vy in (-.5,.5):add(f'{gait}: vy={vy}',gait,vy=vy)
        for yaw in (-math.pi,-1,1,math.pi):add(f'{gait}: yaw={yaw:.2f}',gait,yaw=yaw)
    for height in (.22,.28,.34,.40,.46):add(f'Standing height={height}',height=height)
    for axis in ('roll','pitch'):
        for degrees in (-20,-10,0,10,20):add(f'Standing {axis}={degrees} deg',**{axis:math.radians(degrees)})
    for gait in ('trot','bound'):
        for f in (1.5,2.5,4):add(f'{gait}: frequency={f}',gait,vx=.5,frequency=f)
        for h in (0,.05,.10):add(f'{gait}: swing={h}',gait,vx=.5,swing=h)
    if args.combinations:
        for gait in presets:
            for vx in (.5, 1.):
                for yaw in (-.8, .8):
                    for pose in (-1, 0, 1):
                        add(f'Combined {gait} vx={vx} yaw={yaw} pose={pose}', gait,
                            vx=vx, vy=.2*pose, yaw=yaw, height=.34+.06*pose,
                            roll=math.radians(10)*pose, pitch=-math.radians(10)*pose)
    adapter = None
    if args.ae:
        from go2w_nav.terrain_free_loco.evaluation.latent_recording import LatentRecorder
        adapter=LatentRecorder(args.ae,args.checkpoint,'gait',args.device,args.record_latents)
    elif args.record_latents:
        raise ValueError('--record-latents requires --ae')
    if not args.headless:
        window = ui.Window('Gait Command Sweep', width=590, height=300)
        with window.frame:
            with ui.VStack(spacing=10):
                ui.Label('Live obs -> frozen Gait -> action -> Encoder -> z(16) -> Decoder -> robot' if adapter else 'Original Gait policy',word_wrap=True)
                title=ui.Label('',height=45,word_wrap=True)
                command=ui.Label('',height=90,word_wrap=True)
                actual=ui.Label('',height=80,word_wrap=True)
                ui.Label(f'{args.seconds} s per case; {len(cases)} cases, including combinations={args.combinations}.',word_wrap=True)
    step=0;case=-1;falls=0
    steps_per_case=max(1,round(args.seconds/env.unwrapped.step_dt))
    with torch.inference_mode():
        while launcher.app.is_running() and (args.cycles == 0 or step < args.cycles*len(cases)*steps_per_case):
            start=time.monotonic()
            index=(step//steps_per_case)%len(cases)
            if index!=case:
                case=index
                env.reset()
                name,cmd=cases[case]
                if not args.headless:
                    title.text=f'{case+1}/{len(cases)}  {name}'
                    command.text=f'CMD vx/vy/yaw: {cmd[0]:+.2f} / {cmd[1]:+.2f} / {cmd[2]:+.2f}\nheight={cmd[3]:.2f}  frequency={cmd[4]:.1f}  swing={cmd[9]:.2f}\nroll/pitch={math.degrees(cmd[10]):+.1f} / {math.degrees(cmd[11]):+.1f} deg'
                print('GAIT_CMD',case+1,name,cmd,flush=True)
            term.set_command(cases[case][1])
            obs=env.get_observations()
            action=policy.act_inference(obs)
            if adapter:action=adapter(action,term.command,case)
            obs,_,done,_=env.step(action)
            falls+=int(done.sum().item())
            if not args.headless and step%10==0:
                data=term.robot.data;g=data.projected_gravity_b[0]
                roll=math.degrees(torch.atan2(-g[1],-g[2]).item())
                pitch=math.degrees(torch.asin(g[0].clamp(-1,1)).item())
                v=data.root_lin_vel_b[0];w=data.root_ang_vel_b[0,2].item()
                h=(data.root_pos_w[0,2]-env.unwrapped.scene.env_origins[0,2]).item()
                actual.text=f'ACT vx/vy/yaw: {v[0].item():+.2f} / {v[1].item():+.2f} / {w:+.2f}\nheight={h:.3f}  roll/pitch={roll:+.1f} / {pitch:+.1f} deg\nEpisode terminations: {falls}'
            step+=1
            if not args.headless:time.sleep(max(0,env.unwrapped.step_dt-(time.monotonic()-start)))
    if adapter:
        adapter.save(complete=(args.cycles>0 and step>=args.cycles*len(cases)*steps_per_case),
                     cases=[{'name':n,'command':c} for n,c in cases],terminations=falls)
    print(f'GAIT_SWEEP_OK steps={step} cases={len(cases)} terminations={falls}',flush=True)
    env.close()
except Exception:
    import traceback,os
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    launcher.app.close()
