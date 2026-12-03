"""Held-out local metric diagnostics without model selection."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from go2w_nav.terrain_free_loco.autoencoder.model import load_autoencoder,local_pairs
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise ValueError('Output exists')
torch.set_num_threads(4);torch.manual_seed(2026);rng=np.random.default_rng(2026)
model,state=load_autoencoder(a.checkpoint);parts=[]
for s in ['gait','climb','jump']:
 m=json.loads((a.data/s/'manifest.json').read_text());arrays=[]
 for shard in m['shards']:
  with np.load(a.data/s/shard['file']) as d:arrays.append(d['actions'][d['split']==2])
 x=np.concatenate(arrays);parts.append(x[rng.choice(len(x),1024,replace=False)])
raw=torch.tensor(np.concatenate(parts));labels=torch.arange(3).repeat_interleave(1024)
with torch.no_grad():
 x=(raw-model.mean)/model.scale;z=model.encode(raw);i,j=local_pairs(x,768,4)
 da=(x[i]-x[j]).norm(dim=-1)/4;dz=(z[i]-z[j]).norm(dim=-1)/4;k=state['config']['kappa']
 d={'samples':len(x),'pairs':len(i),'cross_skill_pair_fraction':float((labels[i]!=labels[j]).float().mean()),
    'local_distance_correlation':float(np.corrcoef(da.numpy(),dz.numpy())[0,1]),
    'local_metric_mse':float(((dz/k-da)**2).mean()),'kappa':k,
    'latent_min':z.min(0).values.tolist(),'latent_max':z.max(0).values.tolist(),'latent_std':z.std(0).tolist(),
    'note':'Local test-neighbor diagnostic, not proof of safe/full latent-domain coverage.'}
a.output.write_text(json.dumps(d,indent=2));print(json.dumps(d))
