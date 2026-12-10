"""Train shared variable-latent action AE with configurable skill sampling and local metric loss."""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from go2w_nav.terrain_free_loco.autoencoder.model import ActionAutoencoder, local_pairs, metric_loss

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--device',default='cuda:0')
p.add_argument('--latent-dim',type=int,default=16)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--updates-per-epoch',type=int,default=0,help='0 uses ceil(training frames/batch size)')
p.add_argument('--validation-samples',type=int,default=0,help='Fixed validation subset per skill; 0 uses all')
p.add_argument('--full-validation-interval',type=int,default=50)
p.add_argument('--epochs',type=int,default=100)
p.add_argument('--batch-size',type=int,default=3072)
p.add_argument('--metric-weight',type=float,default=.05)
p.add_argument('--skill-weights',type=float,nargs=3,default=[1,1,1],metavar=('GAIT','CLIMB','JUMP'))
p.add_argument('--resume',type=Path,help='Warm-start model and metric scale; older checkpoints have no optimizer state')
p.add_argument('--lr',type=float,default=1e-3)
a=p.parse_args()
if a.latent_dim<1 or a.batch_size<6 or a.epochs<1 or a.metric_weight<0:p.error('Invalid hyperparameters')
if a.updates_per_epoch<0 or a.validation_samples<0 or a.full_validation_interval<1:p.error('Invalid update/validation settings')
if min(a.skill_weights)<=0:p.error('Skill weights must be positive')
weights=np.asarray(a.skill_weights,dtype=float);weights/=weights.sum()
batch_counts=np.floor(weights*a.batch_size).astype(int)
for i in np.argsort(-(weights*a.batch_size-batch_counts))[:a.batch_size-batch_counts.sum()]:batch_counts[i]+=1
if min(batch_counts)<1:p.error('Batch too small for weights')
a.output.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
start=time.monotonic();skills=['gait','climb','jump'];data={};manifests={}
for skill in skills:
    root=a.data/skill;m=json.loads((root/'manifest.json').read_text());assert m['complete']
    chunks=[]
    for shard in m['shards']:
        path=root/shard['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==shard['sha256']
        with np.load(path) as d:
            keep=~d['context_only'].astype(bool) if 'context_only' in d else np.ones(len(d['actions']),bool)
            chunks.append({k:d[k][keep] for k in ['actions','split','phase']})
    x={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    data[skill]={name:torch.tensor(x['actions'][x['split']==code],device=a.device) for name,code in [('train',0),('val',1),('test',2)]}
    data[skill]['phase_test']=x['phase'][x['split']==2]
    manifests[skill]=m
assert all(m['action_interface']==manifests['gait']['action_interface'] for m in manifests.values())
train=[data[s]['train'] for s in skills]
mean=sum(float(w)*x.double().mean(0) for w,x in zip(weights,train))
second=sum(float(w)*x.double().square().mean(0) for w,x in zip(weights,train))
scale=(second-mean.square()).clamp_min(0).sqrt().clamp_min(1e-3)
model=ActionAutoencoder(mean,scale,latent_dim=a.latent_dim).to(a.device)
source=None
if a.resume:
    source=torch.load(a.resume,map_location=a.device,weights_only=False)
    assert source['latent_dim']==a.latent_dim
    assert source['config']['checkpoint_hashes']=={s:m['checkpoint_sha256'] for s,m in manifests.items()}
    assert torch.allclose(source['model']['mean'],model.mean) and torch.allclose(source['model']['scale'],model.scale)
    model.load_state_dict(source['model'],strict=True)
optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=8,min_lr=1e-5)
if source is not None and 'optimizer' in source:
    optimizer.load_state_dict(source['optimizer'])
    scheduler.load_state_dict(source['scheduler'])
def sample():
    return torch.cat([x[torch.randint(len(x),(int(n),),device=a.device)] for x,n in zip(train,batch_counts)])
# Fixed scale from local pairs at initialization; no validation or test data used.
with torch.no_grad():
    raw=sample();x=(raw-model.mean)/model.scale;z=model.encode(raw);i,j=local_pairs(x)
    da=(x[i]-x[j]).norm(dim=-1)/4;dz=(z[i]-z[j]).norm(dim=-1)/math.sqrt(a.latent_dim)
    kappa=float((dz/(da+1e-8)).median().clamp(.02,.5))
if source is not None:kappa=source['config']['kappa']
config={**vars(a),'latent_dim':a.latent_dim,'kappa':kappa,'architecture':[16,128,64,a.latent_dim,64,128,16],
        'neighbors':4,'anchors':192,'sampling':'weighted skill; empirical within-skill frequencies; context_only excluded',
        'skill_weights':weights.tolist(),'batch_counts':batch_counts.tolist(),
        'split_counts':{s:{k:len(data[s][k]) for k in ['train','val','test']} for s in skills},
        'updates_per_epoch':a.updates_per_epoch or math.ceil(sum(len(x) for x in train)/a.batch_size),
        'checkpoint_hashes':{s:m['checkpoint_sha256'] for s,m in manifests.items()},
        'collection_actuators':{s:m.get('actuator_audit',{}) for s,m in manifests.items()},
        'action_interface':manifests['gait']['action_interface']}
(a.output/'config.json').write_text(json.dumps(config,default=str,indent=2))
validation={}
generator=torch.Generator(device=a.device).manual_seed(a.seed+911)
for s in skills:
    v=data[s]['val']
    validation[s]=v[torch.randperm(len(v),device=a.device,generator=generator)[:a.validation_samples]] if a.validation_samples and len(v)>a.validation_samples else v
@torch.no_grad()
def evaluate(split,full=False):
    model.eval();result={}
    for s in skills:
        raw=validation[s] if split=='val' and not full else data[s][split];errors=[];latents=[]
        for batch in raw.split(8192):
            out,z=model(batch);errors.append(((out-batch)/model.scale).cpu());latents.append(z.cpu())
        e=torch.cat(errors);z=torch.cat(latents);physical=e*model.scale.cpu()
        per=e.square().mean(-1).sqrt()
        result[s]={'mse':float(e.square().mean()),'nrmse_p50_p95_p99':torch.quantile(per,torch.tensor([.5,.95,.99])).tolist(),
            'leg_target_rmse_rad':float((physical[:,:12]*.25).square().mean().sqrt()),
            'wheel_target_rmse_rad_s':float((physical[:,12:]*10).square().mean().sqrt()),
            'latent_saturation':float((z.abs()>.98).float().mean()),'latent_std':z.std(0).tolist()}
        if split=='test':
            result[s]['phase_mse']={str(int(p)):float(e[data[s]['phase_test']==p].square().mean()) for p in np.unique(data[s]['phase_test'])}
    return result
best=math.inf;steps=config['updates_per_epoch']
if source is not None:
    baseline=evaluate('val');best=sum(float(w)*baseline[s]['mse'] for w,s in zip(weights,skills))
    torch.save({'model':model.state_dict(),'latent_dim':a.latent_dim,'epoch':0,'validation_mse':best,'config':config},a.output/'best.pt')
print('AE_TRAIN_PLAN '+json.dumps(dict(updates_per_epoch=steps,total_updates=steps*a.epochs,batch_counts=batch_counts.tolist(),split_counts=config['split_counts'])),flush=True)
for epoch in range(1,a.epochs+1):
    tick=time.monotonic();model.train();totals=torch.zeros(3,device=a.device)
    for _ in range(steps):
        raw=sample();x=(raw-model.mean)/model.scale
        out,z=model(raw);rec=((out-raw)/model.scale).square().mean()
        with torch.no_grad():i,j=local_pairs(x)
        metric=metric_loss(x,z,i,j,kappa);loss=rec+a.metric_weight*metric
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step()
        totals+=torch.stack([loss.detach(),rec.detach(),metric.detach()])
    val=evaluate('val');score=sum(float(w)*val[s]['mse'] for w,s in zip(weights,skills))
    full_val=evaluate('val',full=True) if a.validation_samples and (epoch%a.full_validation_interval==0 or epoch==a.epochs) else None
    scheduler.step(score)
    record={'epoch':epoch,'full_validation':full_val,'train_loss_rec_metric':(totals/steps).tolist(),'validation':val,'val_mean_mse':score,
            'seconds':time.monotonic()-tick,'elapsed_seconds':time.monotonic()-start,'lr':optimizer.param_groups[0]['lr']}
    with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    checkpoint={'model':model.state_dict(),'latent_dim':a.latent_dim,'epoch':epoch,'validation_mse':score,'config':config,
                'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict()}
    if epoch%10==0 or epoch==a.epochs:torch.save(checkpoint,a.output/'last.pt')
    if score<best:
        best=score
        torch.save({'model':model.state_dict(),'latent_dim':a.latent_dim,'epoch':epoch,'validation_mse':score,'config':config,
                    'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict()},a.output/'best.pt')
    print(json.dumps({k:record[k] for k in ['epoch','val_mean_mse','seconds','elapsed_seconds']}),flush=True)
state=torch.load(a.output/'best.pt',map_location=a.device,weights_only=False);model.load_state_dict(state['model'])
report={'best_epoch':state['epoch'],'validation_mse':best,'full_validation':evaluate('val',full=True),'test':evaluate('test'),'elapsed_seconds':time.monotonic()-start}
(a.output/'test_report.json').write_text(json.dumps(report,indent=2))
print('AE_TRAIN_OK '+json.dumps(report),flush=True)
