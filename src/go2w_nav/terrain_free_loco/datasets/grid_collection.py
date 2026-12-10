"""Bounded-memory grid collection; one shard per accepted contiguous stage.

Three preceding accepted frames are included as context-only overlap. Consumers
must honor context_only (not count them as training targets) and source_episode_id.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from .gait_grid import Ledger,decode,OPERATIONS,WEIGHTS,TOTAL,ROLLING_YAW_LIMIT


def quality(velocity,yaw,command,linear_tolerance,yaw_tolerance):
    # Evaluate after 50 response steps. Mean direction and RMSE both matter.
    v=velocity[50:,:2];w=yaw[50:];target=command[:2];turn=command[2]
    le=float(np.sqrt(np.mean(np.sum((v-target)**2,axis=1))));we=float(np.sqrt(np.mean((w-turn)**2)))
    direction=abs(turn)<=.1 or float(np.mean(w))*np.sign(turn)>=.1
    return le<=linear_tolerance and we<=yaw_tolerance and direction,dict(linear_rmse=le,yaw_rmse=we,turn_direction_ok=bool(direction))


def collect_grid(args,env,policy,manifest,output):
    base=env.unwrapped;robot=base.scene['robot'];term=base.command_manager.get_term('base_velocity');n=env.num_envs
    ledger=Ledger(args.coverage_db or output/'coverage.sqlite',args.seed,args.worker_id)
    rng=np.random.default_rng(args.seed+184);age=np.zeros(n,np.int64);stage_age=np.zeros(n,np.int64);episode=np.arange(n,dtype=np.int64);next_episode=n
    split=rng.choice(3,n,p=[.7,.15,.15]);cells=np.zeros(n,np.int64);source=np.full(n,-1,np.int64);ops=np.zeros(n,np.int8);commands=np.zeros((n,12));tails={};buffers={};sample_count=0;shard_count=0;start=time.monotonic();operation_counts={};trace=output/'stages.jsonl'
    target_frames=getattr(args,'grid_target_frames',0);target_reached=False;last_save=time.monotonic()
    manifest.update(target_frames=target_frames,schema_version=3,profile='interval-grid stage-filtered gait transitions',num_envs=n,max_episode_steps=3000,command_interval_steps=150,grid_count=TOTAL,rolling_yaw_range=[-ROLLING_YAW_LIMIT,ROLLING_YAW_LIMIT],command_sampling='weighted one-axis neighbors, reserved globally; cross-gait legal projection',operation_weights=dict(zip(OPERATIONS,WEIGHTS.tolist())),worker_id=args.worker_id,coverage_db=str(Path(args.coverage_db or output/'coverage.sqlite').resolve()),split_note='random per source episode; all retained stages share split',context_note='up to 3 preceding accepted frames repeated with context_only=True; do not use as standalone targets',quality={'response_steps':50,'linear_rmse_tolerance':args.grid_linear_tolerance,'yaw_rmse_tolerance':args.grid_yaw_tolerance,'turn_mean_min':.1},shards=[],samples=0,complete=False)
    cpu=lambda x:x.detach().cpu().numpy().copy()
    preview=getattr(args,'grid_preview',False);last_operation='initial';last_result='Waiting for first 150-step stage'
    if preview:
        import omni.ui as ui
        window=ui.Window('Grid command sampling',width=440,height=290)
        with window.frame:
            with ui.VStack():
                status=ui.Label('Starting...',word_wrap=True,height=210)
                result_label=ui.Label(last_result,word_wrap=True,height=65)
        if base._window is not None:base._window.ui_window.visible=False
    def assign(ids,reset=False):
        nonlocal last_operation
        requests=[(int(i),None if reset else int(cells[i]),None if reset else commands[i]) for i in ids]
        chosen=ledger.reserve_many(requests)
        for i,c,cmd,op in chosen:
            if i==0:last_operation=op
            source[i]=-1 if reset else cells[i];cells[i]=c;commands[i]=cmd;ops[i]=OPERATIONS.index(op) if op in OPERATIONS else -1;operation_counts[op]=operation_counts.get(op,0)+1
        if len(ids):
            tid=torch.as_tensor(ids,device=base.device,dtype=torch.long);term.category[tid]=torch.tensor([decode(int(cells[i]))[0] for i in ids],device=base.device);term.set_command(torch.tensor(commands[ids],device=base.device,dtype=torch.float32),tid)
    def save():
        manifest.update(samples=sample_count,stage_shards=shard_count,coverage=ledger.snapshot(),operation_counts=operation_counts,elapsed_seconds=time.monotonic()-start)
        temp=output/'manifest.tmp';temp.write_text(json.dumps(manifest,indent=2));temp.replace(output/'manifest.json')
    try:
        obs,_=env.reset();assign(np.arange(n),True);obs=env.get_observations();save()
        with torch.inference_mode():
            for step in range(args.steps):
                tick=time.monotonic()
                if target_frames and step%150==0 and sum(ledger.snapshot()['gait_frames'].values())>=target_frames:
                    target_reached=True;break
                if preview:
                    from isaaclab.app import AppLauncher
                    import omni.kit.app
                    if not omni.kit.app.get_app().is_running():break
                actions=policy.act_inference(obs)
                if not torch.isfinite(actions).all():raise ValueError('Nonfinite actions')
                batch={'actions':cpu(actions),'command':cpu(term.command),'root_position':cpu(robot.data.root_pos_w-base.scene.env_origins),'gravity':cpu(robot.data.projected_gravity_b),'root_velocity':cpu(robot.data.root_lin_vel_b),'root_angular_velocity':cpu(robot.data.root_ang_vel_b)}
                for k,v in batch.items():
                    if k not in buffers:buffers[k]=np.empty((150,n,v.shape[-1]),dtype=v.dtype)
                    buffers[k][stage_age,np.arange(n)]=v
                obs,_,done,_=env.step(actions);age+=1;stage_age+=1;done=cpu(done).astype(bool);terminated=cpu(base.termination_manager.terminated).astype(bool)
                finished=np.flatnonzero((stage_age==150)|done);updates=[];records=[]
                for i in finished:
                    length=int(stage_age[i]);cell=int(cells[i]);accepted=False;metrics={}
                    if length==150 and not terminated[i]:accepted,metrics=quality(buffers['root_velocity'][:length,i],buffers['root_angular_velocity'][:length,i,2],commands[i],args.grid_linear_tolerance,args.grid_yaw_tolerance)
                    record=dict(env_id=int(i),source_episode_id=int(episode[i]),split=int(split[i]),grid_id=cell,source_grid_id=int(source[i]),operation=int(ops[i]),start_step=int(age[i]-length),length=length,accepted=bool(accepted),terminated=bool(terminated[i]),command=commands[i].tolist(),**metrics)
                    if accepted:
                        data={k:v[:length,i].copy() for k,v in buffers.items()};data.update(episode_step=np.arange(age[i]-length,age[i],dtype=np.int32),grid_id=np.full(length,cell),source_grid_id=np.full(length,source[i]),gait=np.full(length,decode(cell)[0],np.int8),operation=np.full(length,ops[i],np.int8),phase=np.zeros(length,np.int8),transition=np.arange(length)<50,context_only=np.zeros(length,bool))
                        prefix=tails.get(int(i));tails[int(i)]={k:v[-3:].copy() for k,v in data.items()}
                        if prefix is not None:
                            prefix={k:v.copy() for k,v in prefix.items()};prefix['context_only'][:]=True;data={k:np.concatenate([prefix[k],v]) for k,v in data.items()}
                        count=len(data['actions']);data.update(episode_id=np.full(count,shard_count),source_episode_id=np.full(count,episode[i]),env_id=np.full(count,i),split=np.full(count,split[i],np.int8))
                        name=f'actions_{shard_count:08d}.npz';path=output/name;np.savez_compressed(path,**data);entry=dict(file=name,samples=count,target_samples=length,sha256=hashlib.sha256(path.read_bytes()).hexdigest());manifest['shards'].append(entry);shard_count+=1;sample_count+=length
                    else:tails.pop(int(i),None)
                    updates.append((int(i),cell,length if accepted else 0,not accepted));records.append(record);stage_age[i]=0
                if len(finished):
                    ledger.finish_many(updates)
                    with trace.open('a') as f:
                        for r in records:f.write(json.dumps(r)+'\n')
                    resets=np.flatnonzero(done)
                    for i in resets:tails.pop(int(i),None);age[i]=0;episode[i]=next_episode;next_episode+=1;split[i]=rng.choice(3,p=[.7,.15,.15])
                    continued=finished[~done[finished]];assign(continued);assign(resets,True);obs=env.get_observations()
                    if time.monotonic()-last_save>=30:save();last_save=time.monotonic()
                if preview:
                    c=commands[0];g=decode(int(cells[0]))[0]
                    status.text=(f"{'Rolling' if g==0 else 'Trot' if g==1 else 'Bound'} | Grid {cells[0]} | Change: {last_operation}\n"
                        f"Episode step {age[0]}/3000 | Stage {stage_age[0]}/150\n"
                        f"vx {c[0]:+.2f}  vy {c[1]:+.2f} m/s  yaw {c[2]:+.2f} rad/s\n"
                        f"Height {c[3]:.3f} m | Frequency {c[4]:.2f} Hz\n"
                        f"Clearance {c[9]:.3f} m | Roll {np.degrees(c[10]):+.1f} | Pitch {np.degrees(c[11]):+.1f} deg\n"
                        f"Actual vx {robot.data.root_lin_vel_b[0,0].item():+.2f} | yaw {robot.data.root_ang_vel_b[0,2].item():+.2f}")
                    for r in records:
                        if r['env_id']==0:result_label.text=f"Previous stage: {'ACCEPTED' if r['accepted'] else 'REJECTED'} | steps {r['length']} | terminated {r['terminated']}"
                    xyz=cpu(robot.data.root_pos_w)[0];base.sim.set_camera_view(eye=xyz+np.array([-2.5,-2.5,1.5]),target=xyz)
                    time.sleep(max(0.,base.step_dt-(time.monotonic()-tick)))
                if step%150==149:
                    save();last_save=time.monotonic()
                    print('GRID_PROGRESS',step+1,sample_count,ledger.snapshot(),'elapsed',time.monotonic()-start,flush=True)
        # Incomplete final stages have not passed the quality gate and are not saved.
        manifest.update(complete=True,target_reached=target_reached,discarded_partial_frames=int(stage_age.sum()));save()
    finally:
        ledger.close();env.close()
