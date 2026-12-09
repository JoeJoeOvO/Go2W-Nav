"""Held-out history ablations and autoregressive diagnostics, without simulation or Planner."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.stats import kstest,chi2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from go2w_nav.terrain_free_loco.latent_flow.conditional import load_conditional_flow
from go2w_nav.terrain_free_loco.latent_flow import load_flow
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--unconditional',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(147);rng=np.random.default_rng(147)
out=a.run/'evaluation';out.mkdir(exist_ok=False);m,state=load_conditional_flow(a.run/'best.pt',a.device);u,us=load_flow(a.unconditional,a.device);ae,_=load_autoencoder(state['config']['ae_path'],a.device);assert state['config']['ae_sha256']==us['config']['ae_sha256'];assert hashlib.sha256(Path(state['config']['ae_path']).read_bytes()).hexdigest()==state['config']['ae_sha256']
report={'checkpoint_epoch':state['epoch'],'skills':{},'notes':['NLL summed over 12 dimensions; lower is better. All scoring on held-out trajectories.','Wrong histories permuted within skill, not across skills.','Rollouts are open-loop action-latent generation, NOT robot closed-loop success tests.','Generated sequences initialized by three real latents; history thereafter updated with generated latent.','No Planner code or rewards changed.']}
@torch.no_grad()
def score(t,h):return torch.cat([-m.log_prob(b,c) for b,c in zip(t.split(4096),h.split(4096))])
@torch.no_grad()
def near(z,ref):return torch.cat([torch.cdist(b,ref).min(-1).values/12**.5 for b in z.split(128)])
with torch.inference_mode():
 for skill in ['gait','climb','jump']:
  with np.load(a.run/f'{skill}_windows.npz') as d:
   windows=d['windows'];split=d['split'];shards=d['shard_id'];steps=d['target_step'];testidx=np.where(split==2)[0]
   train=torch.tensor(windows[split==0,3],device=a.device);test=torch.tensor(windows[testidx],device=a.device);val=torch.tensor(windows[split==1,3],device=a.device)
  t=test[:,3];h=test[:,:3];perm=torch.randperm(len(test),device=a.device);real=score(t,h);wrong=score(t,h[perm]);reverse=score(t,h.flip(1));older=h.clone();older[:,:2]=h[perm,:2];oldscore=score(t,older);unc=torch.cat([-u.log_prob(b) for b in t.split(4096)])
  w=torch.cat([m(b[:,3],b[:,:3])[0] for b in test.split(4096)]);sub=w[torch.randperm(len(w),device=a.device)[:10000]].cpu().numpy()
  rt=m.inverse(w[:1024],h[:1024]);d={'n':len(test),'nll':{'correct_history':float(real.mean()),'unconditional_same_targets':float(unc.mean()),'wrong_history':float(wrong.mean()),'reversed_history':float(reverse.mean()),'older_two_shuffled':float(oldscore.mean())},'wrong_history_worse_fraction':float((wrong>real).float().mean()),'roundtrip_latent_max_abs':float((rt-t[:1024]).abs().max()),'roundtrip_action_max_abs':float((ae.decode(rt)-ae.decode(t[:1024])).abs().max()),'gaussian':{'mean_abs':float(abs(sub.mean(0)).mean()),'std_min_max':[float(sub.std(0).min()),float(sub.std(0).max())],'marginal_KS_mean':float(np.mean([kstest(sub[:,j],'norm').statistic for j in range(12)])),'radius_KS':float(kstest((sub**2).sum(1),chi2(12).cdf).statistic)}}
  candidates=[j for j in range(len(windows)-31) if split[j]==2 and shards[j]==shards[j+31] and np.all(np.diff(steps[j:j+32])==1)]
  chosen=rng.choice(candidates,min(128,len(candidates)),False);truth=torch.tensor(np.stack([windows[j:j+32,3] for j in chosen]),device=a.device);history=torch.tensor(windows[chosen,:3],device=a.device);initial=history.clone();reference=train[torch.randperm(len(train),device=a.device)[:30000]];threshold=float(near(val[torch.randperm(len(val),device=a.device)[:3000]],reference).quantile(.95));generated=[]
  for k in range(32):
   z=m.inverse(torch.randn(len(history),12,device=a.device),history);generated.append(z);history=torch.cat([history[:,1:],z[:,None]],1)
  generated=torch.stack(generated,1);d['rollout']={'n_sequences':len(chosen),'nearest_threshold':threshold,'horizons':{}}
  for k in [0,3,15,31]:
   z=generated[:,k];realz=truth[:,k];dz=near(z,reference);dr=near(realz,reference)
   d['rollout']['horizons'][str(k+1)]={'generated_far_fraction':float((dz>threshold).float().mean()),'real_far_fraction':float((dr>threshold).float().mean()),'generated_distance_median':float(dz.median()),'real_distance_median':float(dr.median()),'generated_boundary_fraction':float((z.abs()>=1).any(-1).float().mean())}
  ga=ae.decode(generated);ra=ae.decode(truth);d['rollout']['normalized_action_delta_rms']={'generated':float(((ga[:,1:]-ga[:,:-1])/ae.scale).square().mean().sqrt()),'real_ae_reconstructed':float(((ra[:,1:]-ra[:,:-1])/ae.scale).square().mean().sqrt())}
  np.savez_compressed(out/f'{skill}_diagnostics.npz',correct_nll=real.cpu().numpy(),wrong_nll=wrong.cpu().numpy(),gaussian_coordinates=w.cpu().numpy(),generated=generated.cpu().numpy(),real=truth.cpu().numpy(),initial_history=initial.cpu().numpy());report['skills'][skill]=d;print(skill,json.dumps(d),flush=True)
report['overall_test_nll']=sum(d['n']*d['nll']['correct_history'] for d in report['skills'].values())/sum(d['n'] for d in report['skills'].values());(out/'report.json').write_text(json.dumps(report,indent=2))
rows=[json.loads(s) for s in (a.run/'metrics.jsonl').read_text().splitlines()];fig,ax=plt.subplots(1,2,figsize=(12,4));ax[0].plot([r['epoch'] for r in rows],[r['train_nll'] for r in rows],label='Train');ax[0].plot([r['epoch'] for r in rows],[r['val_nll'] for r in rows],label='Validation');ax[0].axvline(state['epoch'],ls='--',c='gray');ax[0].set(xlabel='Epoch',ylabel='Conditional NLL (12D total)');ax[0].legend()
for s,d in report['skills'].items():ax[1].plot([1,4,16,32],[v['generated_far_fraction'] for v in d['rollout']['horizons'].values()],'-o',label=s)
ax[1].set(xlabel='Autoregressive steps',ylabel='Generated latent far from reference fraction',ylim=(0,1));ax[1].legend();fig.tight_layout();fig.savefig(out/'training_and_rollout.png',dpi=170);print('CONDITIONAL_PRIOR_EVAL_OK',flush=True)
