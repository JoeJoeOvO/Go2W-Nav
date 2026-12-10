"""Quota-based successful-episode collection with stratified command coverage."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from .spatial_selection import inside_window, jump_window
from .collection_integrity import pair_quotas, continuous_steps, recording_latch


def collect_trajectories(args, env, policy, manifest, output, climb_bounds, handoff=None):
    base=env.unwrapped; robot=base.scene['robot']; n=env.num_envs
    term=base.command_manager.get_term('parkour' if args.skill=='jump' else 'base_velocity')
    preview = None
    if getattr(args, 'trajectory_preview', False):
        from .trajectory_preview import TrajectoryPreview
        preview = TrajectoryPreview(base, args.skill, handoff)
    rng=np.random.default_rng(args.seed)
    cells=15 if args.skill=='gait' else (27 if args.skill=='jump' else 36)
    quotas=np.full(cells,args.trajectories//cells);quotas[:args.trajectories%cells]+=1
    target_frames = getattr(args, 'target_frames', 0)
    frame_quota = np.full(cells, target_frames//cells, dtype=np.int64)
    frame_quota[:target_frames%cells] += 1
    worker_index = getattr(args, 'cell_worker_index', 0)
    worker_count = getattr(args, 'cell_worker_count', 1)
    owned_cells = np.arange(cells) % worker_count == worker_index
    frame_quota[~owned_cells] = 0
    pair_quota = pair_quotas(target_frames, cells, worker_index, worker_count)
    cell_frames = np.zeros(cells, dtype=np.int64)
    pair_attempts = np.zeros((cells,3,3), dtype=np.int64)
    pair_frames = np.zeros_like(pair_attempts)
    episode_pair = np.full((n,2), -1, dtype=np.int64)
    def complete():
        return bool((pair_frames >= pair_quota).all()) if target_frames else counts.sum()>=args.trajectories
    initial_quotas=quotas.copy();retired=set()
    counts=np.zeros(cells,int);attempts=np.zeros(cells,int);assigned=np.full(n,-1,int)
    age=np.zeros(n,int);buffer=[[] for _ in range(n)];crossed=np.zeros(n,bool);on_top=np.zeros(n,bool);deviated=np.zeros(n,bool)
    episode_id=np.arange(n);next_id=n
    plans=[None]*n; records=[];started=time.monotonic()
    recording = np.zeros(n, bool)
    baseline_samples = 0
    if getattr(args, 'initial_manifest', None):
        initial = json.loads(args.initial_manifest.read_text())
        if initial['skill'] != args.skill or initial['checkpoint_sha256'] != manifest['checkpoint_sha256']:
            raise ValueError('Initial dataset skill/model mismatch')
        if not initial.get('continuity_audited'):
            raise ValueError('Initial dataset must be continuity audited')
        pair_frames[:] = np.asarray(initial['pair_frames'], dtype=np.int64)
        if np.any(pair_frames[~owned_cells]): raise ValueError('Initial data includes another worker cells')
        cell_frames[:] = pair_frames.sum((1,2))
        counts[:] = initial['coverage_accepted']
        manifest['shards'] = initial['shards'].copy()
        manifest['samples'] = int(cell_frames.sum())
        baseline_samples = manifest['samples']
        records = json.loads((args.initial_manifest.parent/'episodes.json').read_text())
        offset = int(initial['max_episode_id']) + 1
        episode_id += offset; next_id += offset
        manifest['initial_manifest'] = str(args.initial_manifest)
        manifest['initial_samples'] = baseline_samples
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
            remaining=np.maximum(pair_quota-pair_frames,0).sum((1,2)) if target_frames else quotas-counts
            candidates=np.flatnonzero(remaining>0)
            if not len(candidates):assigned[i]=-1;continue
            in_flight=np.bincount(assigned[assigned>=0],minlength=cells)
            scores=((cell_frames+in_flight*250)/np.maximum(frame_quota,1) if target_frames else (counts+in_flight)/np.maximum(quotas,1))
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
                plans[i]=dict(level=cell,height=.1+cell*.7/35,speed=speed)
        if handoff is not None:
            tid = torch.as_tensor(ids, device=base.device, dtype=torch.long)
            handoff.reset(tid)
            if target_frames:
                gt = base.command_manager.get_term('gait_velocity')
                presets = torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,0.,.5]], device=base.device)
                for i in ids:
                    cell = int(assigned[i])
                    if cell < 0: continue
                    # Reserve in-flight combinations, then prioritize unfilled quotas.
                    inflight = np.zeros((3,3),dtype=np.int64)
                    for j in np.flatnonzero(assigned == cell):
                        a0,b0 = episode_pair[j]
                        if a0 >= 0: inflight[a0,b0] += 1
                    score = (pair_frames[cell]+inflight*250)/np.maximum(pair_quota[cell],1)
                    score = np.where(pair_frames[cell]<pair_quota[cell], score, np.inf)
                    a,b = np.unravel_index(np.argmin(score+rng.uniform(0,.1,(3,3))), (3,3))
                    pair_attempts[cell,a,b]+=1;episode_pair[i]=[a,b]
                    c=gt.command[i:i+1].clone();c[:,5:8]=presets[a];c[:,8]=1. if a==0 else gt.cfg.gait_duration;c[:,9]=0. if a==0 else .075
                    gt.category[i]=int(a);gt.set_command(c,[i]);handoff.approach_category[i]=int(a)
                    handoff.departure_category[i]=int(b)
                    handoff.departure_command[i,5:8]=presets[b]
                    handoff.departure_command[i,8]=1. if b==0 else gt.cfg.gait_duration
                    handoff.departure_command[i,9]=0. if b==0 else .075
        base.scene.write_data_to_sim()
        if preview is not None and 0 in ids:
            preview.assigned(int(episode_id[0]), plans[0])
    # Do not use timer resampling for gait: the collector switches exactly at 300.
    if args.skill=='gait': term.cfg.resampling_time_range=(1e9,1e9)
    obs,_=env.reset();assign(list(range(n)));obs=env.get_observations()
    manifest.update(profile='successful trajectories, stratified command quotas',requested_trajectories=args.trajectories,
        coverage_quotas=quotas.tolist(),coverage_cells=('3 gaits x 5 motion families' if args.skill=='gait' else
        ('3 height x 3 distance x 3 lateral bins' if args.skill=='jump' else '36 platform height levels')),
        success_rule=('600 steps without failure' if args.skill=='gait' else
        ('airborne, target height [-.05,+.08], touchdown XY error <=.2m, upright stable >=.3s, no failure' if args.skill=='jump' else
         'on platform, cross back+0.6m within width, landed upright with >=3 contacts and |vz|<0.3 for 0.3s, no failure')),
        split_note='whole accepted trajectories, stratified within command cell: 70/15/15; never split frames')
    if handoff is not None and args.skill == 'climb':
        manifest['success_rule'] = 'on platform, no side bypass, grounded departure handoff, execute Gait for 0.5s without failure'
    if handoff is not None and args.skill == 'jump':
        manifest['success_rule'] = 'airborne and grounded handoff; height [-.05,+.08], touchdown XY error <=.2m latched at handoff; 0.5s departure without failure'
    def save():
        manifest.update(accepted_trajectories=int(counts.sum()),attempted_trajectories=int(attempts.sum()),
                        coverage_accepted=counts.tolist(),coverage_attempts=attempts.tolist(),elapsed_seconds=time.monotonic()-started,
                        final_coverage_quotas=quotas.tolist(),stalled_cells=sorted(retired),
                        target_frames=target_frames, worker_target_frames=int(frame_quota.sum()), cell_worker_index=worker_index, cell_worker_count=worker_count, coverage_frames=cell_frames.tolist(), coverage_frame_quotas=frame_quota.tolist(),
                        pair_attempts=pair_attempts.tolist(), pair_frames=pair_frames.tolist(), pair_frame_quotas=pair_quota.tolist(),
                        recording_rule='latch on entering window; keep every step until episode end',
                        new_samples=manifest['samples']-baseline_samples)
        tmp = output/'manifest.tmp'
        tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(output/'manifest.json')
        (output/'episodes.json').write_text(json.dumps(records,indent=2))
    save()
    with torch.inference_mode():
        for step in range(args.steps):
            tick = time.monotonic()
            if preview is not None and not preview.running(): break
            if complete():break
            switched=[]
            if args.skill=='gait':
                for i in np.flatnonzero((age==300)&(assigned>=0)):
                    values=sample_gait(int(assigned[i]));term.set_command(values,[int(i)]);plans[i].append(values);switched.append(i)
                if switched:obs=env.get_observations()
            actions=handoff.act(obs) if handoff is not None else policy.act_inference(obs)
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
            if handoff is not None:
                end = targets[:,1]+.2 if args.skill=='jump' else climb_bounds[1]
                keep = (pos[:,0]>=handoff.line-.6) & (pos[:,0]<=end)
                batch['controller_id'] = cpu(handoff.stage).astype(np.int8)
                keep |= cpu(handoff.stage == 2)  # Include all 25 departure actions.
                batch['approach_gait'] = cpu(handoff.approach_category)
                batch['current_gait'] = cpu(base.command_manager.get_term('gait_velocity').category)
                batch['departure_gait'] = cpu(handoff.departure_category)
                batch['gait_command'] = cpu(base.command_manager.get_command('gait_velocity'))
            keep = recording_latch(recording, keep)
            if preview is not None:
                preview.draw(int(age[0]), bool(keep[0]), len(buffer[0]), int(counts.sum()), int(attempts.sum()))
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
                elif args.skill=='climb':success &= bool(terms.get('task_succeeded',False) and on_top[i] and not deviated[i] and (handoff is not None or crossed[i]))
                else:success &= terms.get('task_succeeded',False)
                a,b = episode_pair[i]
                room = pair_frames[cell,a,b]<pair_quota[cell,a,b] if target_frames else counts[cell]<quotas[cell]
                contiguous = continuous_steps([r['episode_step'] for r in buffer[i]])
                accepted=bool(success and buffer[i] and room and contiguous)
                rec=dict(episode_id=int(episode_id[i]),cell=cell,length=int(age[i]),selected=len(buffer[i]),
                         accepted=accepted,success=bool(success),continuous=contiguous,termination_terms=terms,commands=plans[i])
                rec['final_position'] = snapshot['position'][i].tolist()
                if args.skill=='climb':
                    rec['climb_checks'] = dict(on_platform=bool(on_top[i]),crossed_and_landed=bool(crossed[i]),
                                              left_platform_width=bool(deviated[i]))
                if args.skill=='jump':
                    rec['jump']={k:float(v[i]) if np.isfinite(v[i]) else None for k,v in snapshot['jump'].items()}
                if accepted:
                    index=int(counts[cell]);q=int(quotas[cell])
                    code=int(rng.choice(3,p=[.7,.15,.15])) if target_frames else (0 if index<int(.7*q) else (1 if index<int(.85*q) else 2))
                    data={k:np.asarray([r[k] for r in buffer[i]]) for k in buffer[i][0]}
                    length=len(buffer[i]);data.update(split=np.full(length,code,np.int8),episode_id=np.full(length,episode_id[i]),
                        env_id=np.full(length,i),coverage_cell=np.full(length,cell))
                    name=f'actions_{int(counts.sum()):05d}.npz';path=output/name
                    np.savez_compressed(path,**data)
                    manifest['shards'].append(dict(file=name,samples=length,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                    manifest['samples']+=length;counts[cell]+=1;cell_frames[cell]+=length;rec['split']=code
                    if handoff is not None:
                        a,b=episode_pair[i]
                        if a>=0: pair_frames[cell,a,b]+=length
                if preview is not None and i == 0: preview.finished(rec)
                records.append(rec);buffer[i]=[];age[i]=0;on_top[i]=crossed[i]=deviated[i]=False
                assigned[i]=-1;episode_pair[i]=[-1,-1];recording[i]=False;episode_id[i]=next_id;next_id+=1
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
            if preview is not None: time.sleep(max(0., base.step_dt-(time.monotonic()-tick)))
    # Final whole-trajectory random splits use the final retained counts,
    # independent of collection order and any redistributed quotas.
    if not target_frames and counts.sum()==args.trajectories:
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
    manifest['complete']=complete();save()
    if preview is not None and not manifest['complete']:
        print('TRAJECTORY_PREVIEW_STOPPED: partial preview data only', flush=True)
        env.close()
        return
    if not manifest['complete']:raise RuntimeError(f'Coverage quotas incomplete: {counts.tolist()} vs {quotas.tolist()}')
    print('TRAJECTORY_COLLECTION_OK',args.skill,int(counts.sum()),manifest['samples'],flush=True)
    env.close()
