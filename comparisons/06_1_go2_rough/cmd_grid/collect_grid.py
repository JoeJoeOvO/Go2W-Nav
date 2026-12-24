"""Evaluate the stock Go2 policy on a controlled 5 x 5 x 5 command grid."""
import sys, argparse, hashlib, json
from pathlib import Path
from importlib.metadata import version
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--seed",type=int,default=42)
p.add_argument("--num_envs",type=int,default=1500)
p.add_argument("--start",type=int,default=0)
p.add_argument("--stop",type=int,default=3)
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
assert a.num_envs==1500
cfg.curriculum.terrain_levels=None
cfg.commands.base_velocity.heading_command=False
cfg.commands.base_velocity.rel_heading_envs=0.
cfg.commands.base_velocity.rel_standing_envs=0.
limits=cfg.commands.base_velocity.ranges
assert all(tuple(lim)==(-1.,1.) for lim in [limits.lin_vel_x,limits.lin_vel_y,limits.ang_vel_z])
assert g.curriculum is False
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
meta=dict(task=task,seed=a.seed,n=a.num_envs,checkpoint=str(a.checkpoint),
          sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),dt=u.step_dt,
          rsl_rl=version('rsl-rl-lib'),isaaclab=version('isaaclab'),torch=torch.__version__,
          names=names,joints=robot.joint_names,asset=cfg.scene.robot.spawn.usd_path)
print("META",meta,flush=True)
from itertools import product
assert set(grid.ravel())==set(range(6))
assert meta['sha256']==json.loads(Path('../metrics.json').read_text())['metadata']['sha256']
device=u.device
terrain=u.scene.terrain
cmd=u.command_manager.get_command('base_velocity')
levels=np.linspace(-1,1,5,dtype=np.float32)
commands=np.array(list(product(levels,repeat=3)),dtype=np.float32)
assert commands.shape==(125,3)
assert np.allclose(g.size,[8.,8.])
def gpu(x):
    return torch.as_tensor(x,device=device)
@torch.inference_mode()
def run(rep):
    # Each map carries two replicates per terrain and command.
    rng=np.random.default_rng(a.seed*1000+rep)
    y,id_cmd,copy=np.indices((6,125,2)).reshape(3,-1)
    rid=rng.permutation(a.num_envs)
    y,id_cmd,copy=y[rid],id_cmd[rid],copy[rid]
    ij=np.empty((len(y),2),int)
    for k in range(6):
        cells=np.argwhere(grid==k)
        ij[y==k]=cells[rng.permutation(np.arange(250)%len(cells))]
    terrain.terrain_levels.copy_(gpu(ij[:,0]))
    terrain.terrain_types.copy_(gpu(ij[:,1]))
    terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels,terrain.terrain_types])
    obs,_=env.reset()
    assert np.allclose(terrain.env_origins.cpu().numpy(),orig[tuple(ij.T)])
    target=gpu(commands[id_cmd])
    directions=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]],np.float32)
    entry=gpu(directions[((rep-1)*2+copy)%4])
    active=torch.full((len(y),),rep==0,device=device)
    elapsed=torch.zeros(len(y),dtype=torch.int32,device=device)
    audit=[]
    max_steps=200 if rep==0 else 285
    for i in range(max_steps):
        xy=robot.data.root_pos_w[:,:2]
        rel=xy-terrain.env_origins[:,:2]
        radius=rel.abs().amax(1)
        active=active|(radius>=2.05)
        requested=torch.where(active[:,None],target,entry)
        # Set the velocity command before recomputing observations. No changes to the actor.
        cmd.copy_(requested)
        obs=env.get_observations()
        action=policy(obs)
        delta=(obs['policy'][:,9:12]-requested).abs().amax(1)
        before=torch.cat([action,cmd,robot.data.root_lin_vel_b[:,:2],robot.data.root_ang_vel_b[:,2:3],
                          xy,rel,torch.where(active,elapsed,-1)[:,None],u.episode_length_buf[:,None],
                          delta[:,None]],1)
        obs,_,dones,_=env.step(action)
        policy.reset(dones)
        audit.append(torch.cat([before,dones[:,None],u.termination_manager.get_term('base_contact')[:,None]],1))
        elapsed=torch.where(active&~dones.bool(),elapsed+1,0)
        active=(active&~dones.bool()) if rep!=0 else torch.ones_like(active)
        if (i+1)%100==0: print('STEP',rep,i+1,flush=True)
    data=torch.stack(audit).cpu().numpy()
    assert data.shape==(max_steps,1500,27)
    assert np.isfinite(data).all() and data[:,:,24].max()==0
    assert np.allclose(terrain.env_origins.cpu().numpy(),orig[tuple(ij.T)])
    # Preserve approach and target trajectory, including synchronized commands and resets.
    np.savez_compressed(f'map{a.seed}_run{rep}.npz',meta=json.dumps(meta),grid=grid,difficulty=difficulty,
                        commands=commands,terrain=y,cmd_id=id_cmd,replicate=copy,cells=ij,
                        action=data[:,:,:12],cmd=data[:,:,12:15],vel=data[:,:,15:18],xy=data[:,:,18:20],
                        rel=data[:,:,20:22],elapsed=data[:,:,22].astype(np.int16),age=data[:,:,23].astype(np.int16),
                        done=data[:,:,25].astype(bool),contact=data[:,:,26].astype(bool))
    print('SAVED',a.seed,rep,'contact',int(data[:,:,26].sum()),'command error',data[:,:,24].max(),flush=True)

for rep in range(a.start,a.stop):
    run(rep)
env.close()
app.close()
