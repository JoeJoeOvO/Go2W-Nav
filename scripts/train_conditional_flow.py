"""Train a generative conditional Flow from contiguous four-frame skill windows."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
from go2w_nav.terrain_free_loco.latent_flow.conditional import ConditionalLatentFlow,load_conditional_flow

def contiguous_indices(ep,env,steps,split):
    if len(ep)<4:return np.empty((0,4),dtype=np.int64)
    ix=np.arange(len(ep)-3)[:,None]+np.arange(4)
    ok=(ep[ix]==ep[ix][:,:1]).all(1)&(env[ix]==env[ix][:,:1]).all(1)&(split[ix]==split[ix][:,:1]).all(1)&(np.diff(steps[ix],axis=1)==1).all(1)
    return ix[ok]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--ae',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=300);p.add_argument('--updates-per-epoch',type=int,default=0);p.add_argument('--validation-samples',type=int,default=0);p.add_argument('--patience',type=int,default=30);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(42);start=time.monotonic()
    ae,meta=load_autoencoder(a.ae,a.device);ae.requires_grad_(False);data={};audit={};dts=[]
    for skill in ['gait','climb','jump']:
        folder=a.data/skill;m=json.loads((folder/'manifest.json').read_text());assert m['complete'];assert m['checkpoint_sha256']==meta['config']['checkpoint_hashes'][skill];assert m['action_interface']==meta['config']['action_interface'];dts.append(m['step_dt'])
        chunks=[];codes=[];shard_ids=[];target_steps=[];seen=set();rejected=0;frames=0;source_splits={};targets_seen=set()
        for si,sh in enumerate(m['shards']):
            path=folder/sh['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==sh['sha256']
            with np.load(path) as d:
                ep=d['episode_id'];env=d['env_id'];sp=d['split'];steps=d['episode_step'];raw=d['actions'];frames+=len(raw)
                # Current collector guarantees one complete accepted trajectory per shard.
                namespace=sh.get('source_namespace','default')
                pairs=set((namespace,int(e),int(p)) for e,p in zip(env,ep));assert len(pairs)==1 and len(np.unique(sp))==1
                assert not seen.intersection(pairs),'Trajectory split across shards requires explicit regrouping';seen.update(pairs)
                ix=contiguous_indices(ep,env,steps,sp);rejected+=max(0,len(raw)-3)-len(ix)
                if 'context_only' in d:ix=ix[~d['context_only'][ix[:,-1]].astype(bool)]
                source_ep=d['source_episode_id'] if 'source_episode_id' in d else ep
                key=(namespace,int(env[0]),int(source_ep[0]));code=int(sp[0])
                assert source_splits.setdefault(key,code)==code,'Source episode split leakage'
                for step in steps[ix[:,-1]]:
                    target_key=(*key,int(step))
                    assert target_key not in targets_seen,'Duplicate prediction target'
                    targets_seen.add(target_key)
                with torch.no_grad():z=ae.encode(torch.tensor(raw,device=a.device)).cpu().numpy()
                if not np.isfinite(z).all() or (abs(z)>=1).any():raise ValueError('Invalid encoder latent')
                chunks.append(z[ix]);codes.append(sp[ix[:,-1]]);shard_ids.extend([si]*len(ix));target_steps.extend(steps[ix[:,-1]].tolist())
        windows=np.concatenate(chunks);split=np.concatenate(codes);np.savez(a.output/f'{skill}_windows.npz',windows=windows,split=split,shard_id=shard_ids,target_step=target_steps)
        data[skill]={i:torch.tensor(windows[split==i],device=a.device) for i in range(3)}
        audit[skill]={'frames':frames,'trajectories':len(seen),'excluded_gap_windows':rejected,'windows':{str(i):len(v) for i,v in data[skill].items()},'manifest_sha256':hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()}
    assert len(set(dts))==1
    train=torch.cat([x[0] for x in data.values()]);target=torch.atanh(train[:,3]).double();hist=train[:,:3].reshape(-1,ae.latent_dim)
    arch={'history_length':3,'layers':8,'hidden':128,'direct_history':True};model=ConditionalLatentFlow(target.mean(0),target.std(0).clamp_min(1e-5),hist.mean(0),hist.std(0).clamp_min(1e-5),**arch).to(a.device)
    cfg={'ae_sha256':hashlib.sha256(a.ae.read_bytes()).hexdigest(),'ae_path':str(a.ae.resolve()),'data':str(a.data.resolve()),'audit':audit,'step_dt':dts[0],'sampling':'empirical windows; random with replacement if fixed updates', 'updates_per_epoch':a.updates_per_epoch,'validation_samples':a.validation_samples,'batch_size':3072,'seed':42,'epochs':a.epochs,'patience':a.patience,'target_preprocessing':'atanh then train target mean/std','history_preprocessing':'raw AE latent standardized with train-history mean/std; oldest first','objective':'conditional NLL summed over 12 dimensions, no auxiliary loss','architecture':arch}
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2));print('DATA_READY',json.dumps(audit),flush=True)
    opt=torch.optim.Adam(model.parameters(),lr=3e-4);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.5,min_lr=1e-5)
    @torch.no_grad()
    def nll(w):return torch.cat([-model.log_prob(b[:,3],b[:,:3]) for b in w.split(4096)])
    val_data={s:v[1][torch.randperm(len(v[1]),device=a.device)[:a.validation_samples]] if a.validation_samples and len(v[1])>a.validation_samples else v[1] for s,v in data.items()}
    best=float('inf');stale=0;train_start=time.monotonic()
    for epoch in range(1,a.epochs+1):
        model.train();total=0.;order=torch.randint(len(train),(a.updates_per_epoch*3072,),device=a.device) if a.updates_per_epoch else torch.randperm(len(train),device=a.device)
        for ids in order.split(3072):
            b=train[ids];loss=-model.log_prob(b[:,3],b[:,:3]).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=loss.item()*len(b)
        model.eval();vals={s:float(nll(val_data[s]).mean()) for s,v in data.items()};score=sum(vals[s]*len(data[s][1]) for s in vals)/sum(len(v[1]) for v in data.values());sched.step(score)
        row={'epoch':epoch,'train_nll':total/len(order),'val_nll':score,'val_per_skill':vals,'lr':opt.param_groups[0]['lr'],'seconds':time.monotonic()-train_start}
        with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if epoch%10==0:torch.save({'model':model.state_dict(),'architecture':arch,'latent_dim':ae.latent_dim,'config':cfg,'epoch':epoch,'val_nll':score,'optimizer':opt.state_dict(),'scheduler':sched.state_dict()},a.output/'last.pt')
        if score<best:
            best=score;stale=0;torch.save({'model':model.state_dict(),'architecture':arch,'latent_dim':ae.latent_dim,'config':cfg,'epoch':epoch,'val_nll':score},a.output/'best.pt')
        else:stale+=1
        print(json.dumps(row),flush=True)
        if stale>=a.patience:break
    model,artifact=load_conditional_flow(a.output/'best.pt',a.device)
    report={'best_epoch':artifact['epoch'],'epochs_executed':epoch,'val_nll':best,'test_nll':{s:float(nll(v[2]).mean()) for s,v in data.items()},'training_seconds':time.monotonic()-train_start,'total_seconds':time.monotonic()-start}
    (a.output/'training_report.json').write_text(json.dumps(report,indent=2));print('CONDITIONAL_PRIOR_TRAIN_OK',json.dumps(report),flush=True)
if __name__=='__main__':main()
