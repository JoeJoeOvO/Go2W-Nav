"""Joint t-SNE of recorded Skill+AE rollouts with original-space overlap checks."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from sklearn.manifold import TSNE,trustworthiness
from sklearn.metrics import pairwise_distances,silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,required=True);p.add_argument('--ae',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
skills=['gait','climb','jump'];rng=np.random.default_rng(42);datasets={};metadata={}
for s in skills:
 with np.load(a.data/f'{s}.npz') as d:datasets[s]={k:d[k] for k in d.files}
 metadata[s]=json.loads((a.data/f'{s}.json').read_text())
 if not metadata[s]['complete']:raise ValueError(f'Incomplete visual sweep: {s}')
 if not np.isfinite(datasets[s]['latent']).all():raise ValueError('Nonfinite latent')
if {m['ae_sha256'] for m in metadata.values()} != {hashlib.sha256(a.ae.read_bytes()).hexdigest()}:
 raise ValueError('Plot checkpoint differs from collection checkpoint')
n=min(800,min(len(d['latent']) for d in datasets.values()))
chosen={}
# Equal skill counts, approximately equal command-case counts within each skill.
for s,d in datasets.items():
 groups=[rng.permutation(np.flatnonzero(d['case']==case)).tolist() for case in np.unique(d['case'])]
 indices=[]
 while len(indices)<n:
  for group in groups:
   if group and len(indices)<n:indices.append(group.pop())
 chosen[s]=np.array(indices)
z=np.concatenate([datasets[s]['latent'][chosen[s]] for s in skills])
raw=np.concatenate([datasets[s]['action'][chosen[s]] for s in skills]);labels=np.repeat(np.arange(3),n)
steps=np.concatenate([datasets[s]['step'][chosen[s]] for s in skills]);cases=np.concatenate([datasets[s]['case'][chosen[s]] for s in skills])
model,_=load_autoencoder(a.ae);x=(raw-model.mean.numpy())/model.scale.numpy()
summary={'ae_sha256':metadata['gait']['ae_sha256'],'samples_per_skill':n,'coverage':{s:{'recorded_frames':len(datasets[s]['latent']),'command_cases':len(np.unique(datasets[s]['case'])),'complete':metadata[s]['complete'],'normalized_action_rmse':float(np.sqrt(np.mean(((datasets[s]['reconstructed']-datasets[s]['action'])/model.scale.numpy())**2)))} for s in skills},'original_space':{},'tsne':[],
 'notes':['All skills embedded jointly; no independent alignment of separate t-SNE plots.',
 'Latent is not restandardized per dimension, preserving trained metric geometry.',
 'Equal samples per skill and approximately equal cases per skill; selected rollout distribution only.',
 'Original-space neighbors exclude same-skill samples within one second (50 simulator steps).',
 't-SNE cluster spacing/area is not a quantitative global distance; overlap is checked in 16-D too.',
 'Single-robot command sweeps, not a multi-seed population test; no claim of universal skill separation.']}
for name,values in [('latent16',z),('standardized_action16',x)]:
 d=pairwise_distances(values)
 exclude=(labels[:,None]==labels[None,:])&(abs(steps[:,None]-steps[None,:])<50)
 d[exclude]=np.inf
 neighbors=np.argsort(d,axis=1)[:,:15]
 matrix=np.array([[np.mean(labels[neighbors[labels==i]]==j) for j in range(3)] for i in range(3)])
 same=labels[:,None]==labels[None,:]
 nearest_same=np.min(np.where(same,d,np.inf),axis=1)
 nearest_other=np.min(np.where(~same,d,np.inf),axis=1)
 summary['original_space'][name]={'silhouette':float(silhouette_score(values,labels)),
   'neighbor_skill_fractions':matrix.tolist(),'cross_skill_neighbor_fraction':float(np.mean(labels[neighbors]!=labels[:,None])),
   'median_nearest_other_over_same':float(np.median(nearest_other/np.maximum(nearest_same,1e-8)))}
fig,axes=plt.subplots(1,3,figsize=(16,5));colors=['#2766c7','#e78524','#31936c'];coords={}
for ax,(seed,perplexity) in zip(axes,[(42,30),(43,30),(42,80)]):
 embedding=TSNE(n_components=2,perplexity=perplexity,random_state=seed,init='pca',learning_rate='auto',max_iter=1500,n_jobs=4).fit_transform(z)
 key=f'seed{seed}_p{perplexity}';coords[key]=embedding
 for i,s in enumerate(skills):
  sel=labels==i;ax.scatter(embedding[sel,0],embedding[sel,1],s=7,alpha=.55,c=colors[i],label=s,rasterized=True)
 ax.set(title=f'Joint t-SNE: seed={seed}, perplexity={perplexity}',xlabel='t-SNE 1',ylabel='t-SNE 2');ax.legend(markerscale=2)
 summary['tsne'].append({'seed':seed,'perplexity':perplexity,'trustworthiness_k10':float(trustworthiness(z,embedding,n_neighbors=10))})
fig.suptitle('Skill + AE: recorded command sweeps (same 16-D latent space)');fig.tight_layout();fig.savefig(a.output/'joint_tsne.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(5,4));m=np.array(summary['original_space']['latent16']['neighbor_skill_fractions']);im=ax.imshow(m,vmin=0,vmax=1,cmap='Blues')
for i in range(3):
 for j in range(3):ax.text(j,i,f'{m[i,j]:.1%}',ha='center',va='center',color='white' if m[i,j]>.5 else 'black')
ax.set(xticks=range(3),yticks=range(3),xticklabels=skills,yticklabels=skills,xlabel='Neighbor skill',ylabel='Query skill',title='16-D latent: 15 nearest neighbors');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(a.output/'latent_neighbor_overlap.png',dpi=180);plt.close(fig)
np.savez_compressed(a.output/'embedding.npz',latent=z,action=raw,labels=labels,steps=steps,cases=cases,**coords)
(a.output/'report.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
