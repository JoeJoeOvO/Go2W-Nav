"""Record stock Isaac Lab Go2 Play without editing the task, policy or simulator."""
import sys, argparse, hashlib, json
from pathlib import Path
from importlib.metadata import version
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--seed",type=int,default=42)
p.add_argument("--num_envs",type=int,default=240)
p.add_argument("--steps",type=int,default=1200)
p.add_argument("--checkpoint",type=Path,default=Path.home()/"isaaclab/logs/rsl_rl/unitree_go2_rough/2026-04-19_16-33-34/model_1499.pt")
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
app=AppLauncher(a).app
import numpy as np
import torch, gymnasium as gym
import isaaclab_tasks
from isaaclab_tasks.utils import load_cfg_from_registry,parse_env_cfg
from isaaclab.terrains import TerrainGenerator
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg,RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
task="Isaac-Velocity-Rough-Unitree-Go2-Play-v0"
cfg=parse_env_cfg(task,device=a.device,num_envs=a.num_envs)
agent=handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(task,"rsl_rl_cfg_entry_point"),version("rsl-rl-lib"))
agent.seed=cfg.seed=a.seed
g=cfg.scene.terrain.terrain_generator
names=list(g.sub_terrains)
grid=np.full((g.num_rows,g.num_cols),-1,int)
difficulty=np.full(grid.shape,np.nan)
# Read actual random tile choices from the generator's local variables.
target=TerrainGenerator._get_terrain_mesh.__code__
def observe(frame,event,arg):
    if event=="call" and frame.f_code is target:
        source=frame.f_back.f_locals
        r,c=source['sub_row'],source['sub_col']
        grid[r,c]=source['sub_index']
        difficulty[r,c]=source['difficulty']
old=sys.getprofile()
try:
    sys.setprofile(observe)
    base=gym.make(task,cfg=cfg)
finally:
    sys.setprofile(old)
assert (grid>=0).all() and np.isfinite(difficulty).all()
print("GRID",grid,flush=True)
env=RslRlVecEnvWrapper(base,clip_actions=agent.clip_actions)
u=env.unwrapped
runner=OnPolicyRunner(env,agent.to_dict(),log_dir=None,device=agent.device)
runner.load(str(a.checkpoint))
policy=runner.get_inference_policy(device=u.device)
robot=u.scene["robot"]
orig=u.scene.terrain.terrain_origins.cpu().numpy()
assert np.allclose(orig[:,:,:2], (np.indices(grid.shape).transpose(1,2,0)+.5-np.array(grid.shape)/2)*g.size,atol=.01)
meta=dict(task=task,seed=a.seed,n=a.num_envs,steps=a.steps,checkpoint=str(a.checkpoint),
          sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),dt=u.step_dt,
          rsl_rl=version('rsl-rl-lib'),isaaclab=version('isaaclab'),torch=torch.__version__,
          names=names,joints=robot.joint_names,asset=cfg.scene.robot.spawn.usd_path)
print("META",meta,flush=True)
obs=env.get_observations()
frames=[]
with torch.inference_mode():
    for i in range(a.steps):
        action=policy(obs)
        command=u.command_manager.get_command('base_velocity')
        vel=robot.data.root_lin_vel_b[:,:2]
        yaw=robot.data.root_ang_vel_b[:,2:3]
        xy=robot.data.root_pos_w[:,:2]
        x=torch.cat([action,command,vel,yaw,xy,u.scene.terrain.env_origins[:,:2],u.episode_length_buf[:,None]],1)
        obs,reward,dones,extras=env.step(action)
        policy.reset(dones)
        frames.append(torch.cat([x,dones[:,None],u.termination_manager.time_outs[:,None],
                                 u.termination_manager.get_term('base_contact')[:,None]],1))
        if i%200==199: print("STEP",i+1,flush=True)
    data=torch.stack(frames).cpu().numpy()
assert data.shape==(a.steps,a.num_envs,26) and np.isfinite(data).all()
np.savez_compressed(f'go2_{a.seed}.npz',meta=json.dumps(meta),grid=grid,difficulty=difficulty,size=g.size,
                    action=data[:,:,:12],cmd=data[:,:,12:15],vel=data[:,:,15:18],xy=data[:,:,18:20],
                    origin=data[:,:,20:22],age=data[:,:,22].astype(int),done=data[:,:,23].astype(bool),
                    timeout=data[:,:,24].astype(bool),contact=data[:,:,25].astype(bool))
print("SAVED",a.seed,flush=True)
env.close()
app.close()
