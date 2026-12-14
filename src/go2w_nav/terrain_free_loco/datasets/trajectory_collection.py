"""Quota-based successful-episode collection with stratified command coverage."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from .spatial_selection import inside_window, jump_window


def collect_trajectories(args, env, policy, manifest, output, climb_bounds):
    base=env.unwrapped; robot=base.scene['robot']; n=env.num_envs
    term=base.command_manager.get_term('parkour' if args.skill=='jump' else 'base_velocity')
    rng=np.random.default_rng(args.seed)
    if args.skill=='climb':
        generator=base.cfg.scene.terrain.terrain_generator
        platform=generator.sub_terrains['high_platform']
        cells=platform.num_height_levels
        if (not generator.curriculum or generator.num_rows!=cells
                or tuple(generator.difficulty_range)!=(0.,1.)):
            raise ValueError('Climb quotas require one ordered terrain row per platform height')
        heights_by_row=np.linspace(*platform.platform_height_range, num=cells).tolist()
        manifest['platform_heights_m']=heights_by_row
    else:
        cells=15 if args.skill=='gait' else 27
    quotas=np.full(cells,args.trajectories//cells);quotas[:args.trajectories%cells]+=1
    initial_quotas=quotas.copy();retired=set()
    counts=np.zeros(cells,int);attempts=np.zeros(cells,int);assigned=np.full(n,-1,int)
    age=np.zeros(n,int);buffer=[[] for _ in range(n)];crossed=np.zeros(n,bool);on_top=np.zeros(n,bool);deviated=np.zeros(n,bool)
    episode_id=np.arange(n);next_id=n
    plans=[None]*n; records=[];started=time.monotonic()
    cpu=lambda t:t.detach().cpu().numpy().copy()
    snapshot={};compute=base.termination_manager.compute
    def capture():
        done=compute()
        snapshot['position']=cpu(robot.data.root_pos_w-base.scene.env_origins)
        snapshot['gravity']=cpu(robot.data.projected_gravity_b)
        snapshot['velocity']=cpu(robot.data.root_lin_vel_b)
        snapshot['terms']={name:cpu(base.termination_manager.get_term(name)) for name in base.termination_manager.active_terms}
        if args.skill=='jump':
            snapshot['jump']={key:cpu(getattr(term,key)) for key in ['touchdown_seen','touchdown_error','flight_peak_height','air_seen']}
        return done
    base.termination_manager.compute=capture
    def sample_gait(cell):
        gait,kind=divmod(cell,5);c=term.cfg
        u=lambda bounds:float(rng.uniform(*bounds))
        vx,vy,yaw=u(c.lin_vel_x),u(c.lin_vel_y),u((-.5,.5) if gait==0 else c.ang_vel_z)
        if kind==0:vx=vy=yaw=0.
        elif kind==1:vy=yaw=0.
        elif kind==2:vx=yaw=0.
        elif kind==3:vx=vy=0.
        roll,pitch=(0.,0.) if rng.random()<.2 else (u(c.body_roll),u(c.body_pitch))
        phases=[(0,0,0),(.5,0,0),(0,0,.5)][gait]
        return [vx,vy,yaw,u(c.body_height),u(c.frequency),*phases,1 if gait==0 else .5,
                0 if gait==0 else u(c.footswing_height),roll,pitch]
    def assign(ids):
        for i in ids:
            remaining=quotas-counts
            candidates=np.flatnonzero(remaining>0)
            if not len(candidates):assigned[i]=-1;continue
            in_flight=np.bincount(assigned[assigned>=0],minlength=cells)
            scores=(counts+in_flight)/np.maximum(quotas,1)
            cell=int(candidates[np.argmin(scores[candidates]+rng.uniform(0,1e-4,len(candidates)))])
            assigned[i]=cell
            if args.skill=='gait':
                values=sample_gait(cell);term.category[i]=cell//5
                term.set_command(values,[i]);plans[i]=[values]
            elif args.skill=='jump':
                h,d,y=np.unravel_index(cell,(3,3,3))
                values=[rng.uniform(.1+h*.2/3,.1+(h+1)*.2/3),
                        term.cfg.front_leg_takeoff_line_x+rng.uniform(.3+d*.7/3,.3+(d+1)*.7/3),
                        rng.uniform(-.25+y*.5/3,-.25+(y+1)*.5/3)]
                speed_bin=(int(attempts[cell])+int(in_flight[cell]))%3
                speed=float(rng.uniform(.2+speed_bin*1.3/3,.2+(speed_bin+1)*1.3/3))
                term.continuous_target[i]=torch.tensor(values,device=base.device)
                term.forward_speed[i]=speed;term.vel_command_b[i]=torch.tensor([speed,0,0],device=base.device)
                term.is_standing_env[i]=False;plans[i]=dict(target=values,speed=speed)
            else:
                terrain=base.scene.terrain
                terrain.terrain_levels[i]=cell
                terrain.env_origins[i]=terrain.terrain_origins[cell,terrain.terrain_types[i]]
                base.scene.env_origins[i]=terrain.env_origins[i]
                # The automatic reset occurred at the previous tile. Move the new
                # grounded root to the chosen tile while keeping randomized joints.
                root=robot.data.root_state_w[i:i+1].clone()
                root[:,:3]=robot.data.default_root_state[i:i+1,:3]+base.scene.env_origins[i:i+1]
                root[:,0]-=1.;root[:,7:]=0.
                robot.write_root_state_to_sim(root,env_ids=torch.tensor([i],device=base.device))
                speed=float(rng.uniform(.5,1.))
                term.vel_command_b[i,0]=speed
                plans[i]=dict(level=cell,height=heights_by_row[cell],speed=speed)
        base.scene.write_data_to_sim()
    # Do not use timer resampling for gait: the collector switches exactly at 300.
    if args.skill=='gait': term.cfg.resampling_time_range=(1e9,1e9)
    obs,_=env.reset();assign(list(range(n)));obs=env.get_observations()
    manifest.update(profile='successful trajectories, stratified command quotas',requested_trajectories=args.trajectories,
        coverage_quotas=quotas.tolist(),coverage_cells=('3 gaits x 5 motion families' if args.skill=='gait' else
        ('3 height x 3 distance x 3 lateral bins' if args.skill=='jump' else f'{cells} platform height levels')),
        success_rule=('600 steps without failure' if args.skill=='gait' else
        ('airborne, target height [-.05,+.08], touchdown XY error <=.2m, upright stable >=.3s, no failure' if args.skill=='jump' else
         'on platform, cross back+0.6m within width, upright near ground, no failure through episode')),
        split_note='whole accepted trajectories, stratified within command cell: 70/15/15; never split frames')
    def save():
        manifest.update(accepted_trajectories=int(counts.sum()),attempted_trajectories=int(attempts.sum()),
                        coverage_accepted=counts.tolist(),coverage_attempts=attempts.tolist(),elapsed_seconds=time.monotonic()-started,
                        final_coverage_quotas=quotas.tolist(),stalled_cells=sorted(retired))
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
        (output/'episodes.json').write_text(json.dumps(records,indent=2))
    save()
    with torch.inference_mode():
        for step in range(args.steps):
            if counts.sum()>=args.trajectories:break
            switched=[]
            if args.skill=='gait':
                for i in np.flatnonzero((age==300)&(assigned>=0)):
                    values=sample_gait(int(assigned[i]));term.set_command(values,[int(i)]);plans[i].append(values);switched.append(i)
                if switched:obs=env.get_observations()
            actions=policy.act_inference(obs)
            if not torch.isfinite(actions).all():raise ValueError('nonfinite actions')
            pos=cpu(robot.data.root_pos_w-base.scene.env_origins)
            phase=np.zeros(n,np.int8)
            if args.skill=='jump':
                phase[cpu(term.active)]=1;phase[cpu(term.air_seen & ~term.touchdown_seen)]=2;phase[cpu(term.touchdown_seen)]=3
                targets=cpu(term.target_descriptor)
                keep=inside_window(pos[:,0],jump_window(term.cfg.front_leg_takeoff_line_x,targets[:,1]))
            else:keep=inside_window(pos[:,0],climb_bounds) if args.skill=='climb' else np.ones(n,bool)
            batch=dict(actions=cpu(actions),command=cpu(term.command),root_position=pos,
                       gravity=cpu(robot.data.projected_gravity_b),root_velocity=cpu(robot.data.root_lin_vel_b),
                       root_angular_velocity=cpu(robot.data.root_ang_vel_b),phase=phase)
            if args.skill=='jump':batch['target_descriptor']=targets
            for i in np.flatnonzero(keep & (assigned>=0)):
                buffer[i].append({k:v[i] for k,v in batch.items()}|dict(episode_step=int(age[i])))
            obs,_,done,_=env.step(actions);age+=1
            if args.skill=='climb':
                p=snapshot['position'];g=snapshot['gravity'];over=(p[:,0]>=1.5)&(p[:,0]<=3.)
                heights=np.array([plans[i]['height'] if plans[i] else 0 for i in range(n)])
                on_top|=over&(abs(p[:,1])<.9)&(p[:,2]>heights+.18)
                deviated|=over&(abs(p[:,1])>1.)
                crossed|=(p[:,0]>=climb_bounds[1])&(abs(p[:,1])<1.)&(p[:,2]<.65)&(g[:,2]<-.9)
            finished=cpu(done).astype(bool)
            for i in np.flatnonzero(finished):
                cell=int(assigned[i])
                if cell<0:continue
                attempts[cell]+=1
                terms={k:bool(v[i]) for k,v in snapshot['terms'].items()}
                failures=[k for k,v in terms.items() if v and k not in ('time_out','task_succeeded')]
                success=not failures
                if args.skill=='gait':success &= age[i]==600 and terms.get('time_out',False)
                elif args.skill=='climb':success &= bool(on_top[i] and crossed[i] and not deviated[i])
                else:success &= terms.get('task_succeeded',False)
                accepted=bool(success and buffer[i] and counts[cell]<quotas[cell])
                rec=dict(episode_id=int(episode_id[i]),cell=cell,length=int(age[i]),selected=len(buffer[i]),
                         accepted=accepted,success=bool(success),termination_terms=terms,commands=plans[i])
                rec['final_position'] = snapshot['position'][i].tolist()
                if args.skill=='climb':
                    rec['climb_checks'] = dict(on_platform=bool(on_top[i]),crossed_and_landed=bool(crossed[i]),
                                              left_platform_width=bool(deviated[i]))
                if args.skill=='jump':
                    rec['jump']={k:float(v[i]) if np.isfinite(v[i]) else None for k,v in snapshot['jump'].items()}
                if accepted:
                    index=int(counts[cell]);q=int(quotas[cell])
                    code=0 if index<int(.7*q) else (1 if index<int(.85*q) else 2)
                    data={k:np.asarray([r[k] for r in buffer[i]]) for k in buffer[i][0]}
                    length=len(buffer[i]);data.update(split=np.full(length,code,np.int8),episode_id=np.full(length,episode_id[i]),
                        env_id=np.full(length,i),coverage_cell=np.full(length,cell))
                    name=f'actions_{int(counts.sum()):05d}.npz';path=output/name
                    np.savez_compressed(path,**data)
                    manifest['shards'].append(dict(file=name,samples=length,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                    manifest['samples']+=length;counts[cell]+=1;rec['split']=code
                records.append(rec);buffer[i]=[];age[i]=0;on_top[i]=crossed[i]=deviated[i]=False
                assigned[i]=-1;episode_id[i]=next_id;next_id+=1
            ids=np.flatnonzero(finished).tolist()
            if args.redistribute_stalled:
                for cell in range(cells):
                    limit=max(100,int(initial_quotas[cell])*5)
                    if cell not in retired and attempts[cell]>=limit and counts[cell]<quotas[cell]:
                        retired.add(cell)
                        deficit=int(quotas[cell]-counts[cell]);quotas[cell]=counts[cell]
                        recipients=[c for c in range(cells) if c not in retired]
                        if not recipients:raise RuntimeError('No feasible coverage cells remain')
                        for k in range(deficit):quotas[recipients[k%len(recipients)]]+=1
                        print('STALLED_CELL',cell,'attempts',int(attempts[cell]),'accepted',int(counts[cell]),'redistributed',deficit,flush=True)
            if ids:
                assign(ids);obs=env.get_observations()
            if args.skill=='jump':term.completed_evaluations.clear()
            if step%100==0 or ids and counts.sum()>=args.trajectories:
                save();print('TRAJECTORY_PROGRESS',args.skill,step,int(counts.sum()),'/',args.trajectories,'attempts',int(attempts.sum()),'samples',manifest['samples'],flush=True)
    # Final whole-trajectory random splits use the final retained counts,
    # independent of collection order and any redistributed quotas.
    if counts.sum()==args.trajectories:
        split_rng=np.random.default_rng(args.seed+9871)
        accepted_records=[r for r in records if r['accepted']]
        for cell in range(cells):
            indices=[i for i,r in enumerate(accepted_records) if r['cell']==cell]
            split_rng.shuffle(indices)
            for rank,index in enumerate(indices):
                code=0 if rank<int(.7*len(indices)) else (1 if rank<int(.85*len(indices)) else 2)
                shard=manifest['shards'][index];path=output/shard['file']
                with np.load(path) as f:data={k:f[k] for k in f.files}
                data['split']=np.full(len(data['actions']),code,np.int8)
                np.savez_compressed(path,**data)
                shard['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                accepted_records[index]['split']=code
    manifest['complete']=bool(counts.sum()==args.trajectories);save()
    if not manifest['complete']:raise RuntimeError(f'Coverage quotas incomplete: {counts.tolist()} vs {quotas.tolist()}')
    print('TRAJECTORY_COLLECTION_OK',args.skill,int(counts.sum()),manifest['samples'],flush=True)
    env.close()
