"""Train a frozen-AE latent prior, with train-only preprocessing and validation selection."""
import argparse,json,hashlib,sys,time,math
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
from go2w_nav.terrain_free_loco.latent_flow import LatentFlow
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--ae',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=60);p.add_argument('--device',default='cuda:0');p.add_argument('--sampling',choices=['empirical','balanced'],default='empirical');p.add_argument('--patience',type=int,default=30);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);tick=time.time()
ae,ae_meta=load_autoencoder(a.ae,a.device);ae.requires_grad_(False);skills=['gait','climb','jump'];data={};hashes={}
for skill in skills:
 m=json.loads((a.data/skill/'manifest.json').read_text());assert m['complete'];assert m['checkpoint_sha256']==ae_meta['config']['checkpoint_hashes'][skill];hashes[skill]=m['checkpoint_sha256'];rows=[];splits=[]
 for shard in m['shards']:
  f=a.data/skill/shard['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==shard['sha256']
  with np.load(f) as d:rows.append(d['actions']);splits.append(d['split'])
 raw=np.concatenate(rows);split=np.concatenate(splits)
 with torch.inference_mode():z=torch.cat([ae.encode(b) for b in torch.tensor(raw,device=a.device).split(8192)])
 if (z.abs()>=1).any():raise ValueError('Saturated encoder values require explicit treatment')
 data[skill]={name:z[torch.tensor(split==code,device=a.device)] for code,name in enumerate(['train','val','test'])}
 np.savez_compressed(a.output/f'{skill}_latent.npz',latent=z.cpu().numpy(),split=split)
train=torch.cat([data[s]['train'] for s in skills]);h=torch.atanh(train).double();mean=h.mean(0);std=h.std(0).clamp_min(1e-5)
model=LatentFlow(mean,std).to(a.device);opt=torch.optim.Adam(model.parameters(),lr=3e-4);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.5,min_lr=1e-5)
config={'ae_sha256':hashlib.sha256(a.ae.read_bytes()).hexdigest(),'ae_path':str(a.ae),'skill_hashes':hashes,'seed':42,'layers':8,'hidden':128,'batch_size':3072,'epochs':a.epochs,'lr':3e-4,'sampling':a.sampling,'patience':a.patience,'data':str(a.data),'preprocessing':'atanh + train mean/std; no clipping','objective':'full latent negative log likelihood with all Jacobians','samples':{s:{k:len(v) for k,v in d.items()} for s,d in data.items()}}
(a.output/'config.json').write_text(json.dumps(config,indent=2));best=float('inf');stale=0;steps=math.ceil(len(train)/3072)
@torch.no_grad()
def evaluate(split):return {s:float(torch.cat([-model.log_prob(b) for b in data[s][split].split(8192)]).mean()) for s in skills}
for epoch in range(1,a.epochs+1):
 model.train();total=0;seen=0
 order=torch.randperm(len(train),device=a.device)
 for batch_index in range(steps):
  z=(train[order[batch_index*3072:(batch_index+1)*3072]] if a.sampling=='empirical' else torch.cat([d['train'][torch.randint(len(d['train']),(1024,),device=a.device)] for d in data.values()]))
  loss=-model.log_prob(z).mean()
  if not torch.isfinite(loss):raise ValueError('Nonfinite NLL')
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=loss.item()*len(z);seen+=len(z)
 model.eval();val=evaluate('val');score=(sum(val[s]*len(data[s]['val']) for s in skills)/sum(len(data[s]['val']) for s in skills) if a.sampling=='empirical' else sum(val.values())/3);sched.step(score)
 record={'epoch':epoch,'train_nll':total/seen,'val_nll':score,'val_per_skill':val,'elapsed_seconds':time.time()-tick}
 with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
 if score<best:
  best=score;stale=0;torch.save({'model':model.state_dict(),'layers':8,'hidden':128,'latent_dim':ae.latent_dim,'config':config,'epoch':epoch,'val_nll':score},a.output/'best.pt')
 else:stale+=1
 print(json.dumps(record),flush=True)
 if stale>=a.patience:break
state=torch.load(a.output/'best.pt',map_location=a.device,weights_only=False);model.load_state_dict(state['model']);report={'best_epoch':state['epoch'],'val_nll':state['val_nll'],'test_nll':evaluate('test'),'seconds':time.time()-tick};(a.output/'training_report.json').write_text(json.dumps(report,indent=2));print('FLOW_TRAIN_OK',flush=True)
