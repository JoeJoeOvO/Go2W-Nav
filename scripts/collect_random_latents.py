"""Headless continuous-command Skill+AE rollouts; preserves original training config."""
import argparse,sys,json,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--skill',choices=['gait','climb','jump'],required=True)
p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--ae',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=32)
p.add_argument('--steps',type=int,default=3000);p.add_argument('--seed',type=int,default=20261202)
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.output.exists() or a.output.with_suffix('.json').exists():p.error('Output already exists')
launcher=AppLauncher(a)
try:
 import numpy as np,torch,gymnasium as gym
 from isaaclab.utils.io import dump_yaml
 from go2w_nav.terrain_free_loco.tasks import configs
 from go2w_nav.common.rl.modules import ActorCritic
 from go2w_nav.common.rl.isaac_wrapper import RslRlVecEnvWrapper
 from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
 task=f'Go2W-Nav-{a.skill.title()}-v0'
 cfg,agent=configs(task,play=a.skill=='jump');cfg.seed=a.seed;cfg.scene.num_envs=a.num_envs;cfg.sim.device=a.device
 cfg.observations.policy.enable_corruption=False;cfg.observations.critic.enable_corruption=False
 for term in vars(cfg.commands).values():
  if hasattr(term,'debug_vis'):term.debug_vis=False
 if a.skill=='gait':
  c=cfg.commands.base_velocity;c.standing_probability=0.;c.level_probability=0.;c.heading_command=False;c.rel_heading_envs=0.;c.resampling_time_range=(3.,6.)
 platform_heights=[]
 if a.skill=='climb':
  from go2w_nav.terrain_free_loco.skills.climb.terrains.high_platform import high_platform_terrain
  # Each generated tile receives a continuous random difficulty; avoid discrete training-height quantization.
  def continuous_platform(difficulty,c):
   c=copy.deepcopy(c);lo,hi=c.platform_height_range;h=lo+float(difficulty)*(hi-lo);c.platform_height_range=(h,h)
   platform_heights.append(h)
   return high_platform_terrain(difficulty,c)
  t=cfg.scene.terrain.terrain_generator;t.num_rows=8;t.num_cols=8;t.curriculum=False;t.seed=a.seed;t.use_cache=False
  t.sub_terrains['high_platform'].function=continuous_platform
  cfg.scene.terrain.max_init_terrain_level=7;cfg.curriculum.terrain_levels=None
 if a.skill=='jump':
  c=cfg.commands.parkour;c.command_schedule=None;c.continuous_target_height_range=(.1,.3)
  c.continuous_target_x_range=(c.front_leg_takeoff_line_x+.3,c.front_leg_takeoff_line_x+1.)
  c.continuous_target_y_range=(-.25,.25);c.forward_speed_range=(.1,2.);c.speed_endpoint_probability=0.
 a.output.parent.mkdir(parents=True,exist_ok=True)
 dump_yaml(str(a.output.with_suffix('.yaml')),cfg)
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 if state['task']!=task:raise ValueError('Wrong skill checkpoint')
 model,ae_state=load_autoencoder(a.ae,a.device);model.requires_grad_(False)
 digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 if ae_state['config']['checkpoint_hashes'][a.skill]!=digest(a.checkpoint):raise ValueError('Checkpoint provenance mismatch')
 env=RslRlVecEnvWrapper(gym.make(task,cfg=cfg),clip_actions=state['cfg'].get('clip_actions'));base=env.unwrapped
 obs=env.get_observations();pc=dict(state['cfg']['policy']);pc.pop('class_name')
 policy=ActorCritic(obs,state['cfg']['obs_groups'],env.num_actions,**pc).to(a.device)
 policy.load_state_dict(state['model_state_dict']);policy.eval().requires_grad_(False)
 interface=[]
 for name in base.action_manager.active_terms:
  t=base.action_manager.get_term(name)
  scale=t._scale
  if torch.is_tensor(scale):scale=scale.detach().cpu().numpy().tolist()
  interface.append({'name':name,'joints':t._joint_names,'scale':scale})
 ids=np.arange(a.num_envs);episode=np.zeros(a.num_envs,dtype=int);rows=[];ended=0
 cpu=lambda x:x.detach().cpu().numpy().copy()
 with torch.inference_mode():
  for step in range(a.steps):
   action=policy.act_inference(obs);reconstructed,z=model(action)
   if not torch.isfinite(reconstructed).all():raise ValueError('Nonfinite reconstruction')
   term=base.command_manager.get_term('parkour' if a.skill=='jump' else 'base_velocity')
   if step%5==0:
    row=dict(action=cpu(action),reconstructed=cpu(reconstructed),latent=cpu(z),command=cpu(term.command),env_id=ids.copy(),episode_id=episode.copy(),step=np.full(a.num_envs,step),case=episode*a.num_envs+ids,phase=np.zeros(a.num_envs,dtype=int))
    if a.skill=='gait':row['gait_category']=cpu(term.category)
    if a.skill=='jump':
     phase=term.active.long()+(term.active & term.air_seen & ~term.touchdown_seen).long();phase[term.touchdown_seen]=3;phase[term.locomotion_only]=4
     row['phase']=cpu(phase);row['target']=cpu(term.continuous_target);row['speed']=cpu(term.forward_speed)
    if a.skill=='climb':
     row['terrain_level']=cpu(base.scene.terrain.terrain_levels);row['terrain_type']=cpu(base.scene.terrain.terrain_types)
    rows.append(row)
   obs,_,done,_=env.step(reconstructed);d=cpu(done).astype(bool);episode+=d;ended+=int(d.sum())
   if (step+1)%500==0:print('COLLECT',a.skill,step+1,'episodes',ended,flush=True)
 data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
 np.savez_compressed(a.output,**data)
 meta=dict(complete=True,skill=a.skill,seed=a.seed,num_envs=a.num_envs,steps=a.steps,samples=len(data['latent']),stride=5,step_dt=base.step_dt,ae_sha256=digest(a.ae),skill_sha256=digest(a.checkpoint),action_interface=interface,completed_episodes=ended,pipeline='live obs -> frozen skill -> action -> encoder -> latent -> decoder -> executed action',sampling='continuous random commands; climb continuous random platform tiles; Jump ground starts; training randomization retained for gait/climb')
 if a.skill=='climb':meta['generated_platform_heights']=platform_heights
 a.output.with_suffix('.json').write_text(json.dumps(meta,indent=2));print('COLLECT_OK',a.skill,meta['samples'],flush=True);env.close()
except Exception:
 import traceback,os
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:launcher.app.close()
