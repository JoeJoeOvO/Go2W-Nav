"""Action AE reconstruction errors on all recorded closed-loop samples."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--ae',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
model,_=load_autoencoder(a.ae);scale=model.scale.numpy();skills=['gait','climb','jump'];report={};tails={}
fig,axes=plt.subplots(1,3,figsize=(17,4.5));colors=['#2766c7','#e78524','#31936c']
def stats(e):
 return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),abs_error_p95=float(np.quantile(abs(e),.95)),abs_error_p99=float(np.quantile(abs(e),.99)),abs_error_max=float(np.max(abs(e))))
for si,s in enumerate(skills):
 d=np.load(a.data/f'{s}.npz');meta=json.loads((a.data/f'{s}.json').read_text());err=d['reconstructed']-d['action'];norm=err/scale
 if not meta['complete'] or not np.isfinite(err).all():raise ValueError('Incomplete or nonfinite data')
 per=np.sqrt(np.mean(norm**2,axis=0));frame=np.sqrt(np.mean(norm**2,axis=1));names=[];physical=[]
 top=np.argsort(frame)[-5:][::-1];mask=d['step']>0
 tails[s]={'frames_rmse_above_0_1':int((frame>.1).sum()),'frames_rmse_above_1':int((frame>1).sum()),'excluding_initial_step':{'normalized_rmse':float(np.sqrt(np.mean(norm[mask]**2))),'frames_rmse_above_0_1':int((frame[mask]>.1).sum())},'top_frames':[{'row':int(i),'env_id':int(d['env_id'][i]),'step':int(d['step'][i]),'phase':int(d['phase'][i]),'rmse':float(frame[i]),'max_abs_raw_action':float(abs(d['action'][i]).max()),'max_abs_latent':float(abs(d['latent'][i]).max())} for i in top]}
 for term in meta['action_interface']:
  names+=term['joints'];t=np.asarray(term['scale']);physical.extend(np.broadcast_to(t if t.ndim<2 else t[0],(len(term['joints']),)).tolist())
 physical=np.asarray(physical)
 report[s]=dict(samples=len(err),raw_action=stats(err),normalized=stats(norm),frame_normalized_rmse_quantiles={str(q):float(np.quantile(frame,q)) for q in [.5,.95,.99,1.]},per_joint=[dict(joint=name,normalized_rmse=float(per[j]),raw_rmse=float(np.sqrt(np.mean(err[:,j]**2))),target_rmse=float(np.sqrt(np.mean((err[:,j]*physical[j])**2))),unit='rad' if j<12 else 'rad/s') for j,name in enumerate(names)],leg_target_error_rad=stats(err[:,:12]*physical[:12]),wheel_target_error_rad_s=stats(err[:,12:]*physical[12:]),variance_explained=1-float(np.sum(err**2)/np.sum((d['action']-d['action'].mean(axis=0))**2)),command_min=d['command'].min(axis=0).tolist(),command_max=d['command'].max(axis=0).tolist())
 if s=='gait':report[s]['gait_category_counts']={str(k):int((d['gait_category']==k).sum()) for k in np.unique(d['gait_category'])}
 if s=='climb':report[s]['generated_platform_heights']=meta['generated_platform_heights'];report[s]['occupied_tiles']=len(np.unique(np.stack([d['terrain_level'],d['terrain_type']],axis=1),axis=0))
 if s=='jump':report[s]['target_min']=d['target'].min(axis=0).tolist();report[s]['target_max']=d['target'].max(axis=0).tolist();report[s]['speed_range']=[float(d['speed'].min()),float(d['speed'].max())];report[s]['phase_errors']={str(k):dict(samples=int((d['phase']==k).sum()),**stats(norm[d['phase']==k])) for k in np.unique(d['phase'])}
 axes[0].bar(np.arange(16)+(si-1)*.25,per,width=.25,color=colors[si],label=s)
 sorted_error=np.sort(frame);axes[1].plot(sorted_error,np.arange(1,len(frame)+1)/len(frame),color=colors[si],label=s)
 axes[2].bar(si-.15,report[s]['leg_target_error_rad']['rmse'],width=.3,color=colors[si]);axes[2].bar(si+.15,report[s]['leg_target_error_rad']['abs_error_p99'],width=.3,color=colors[si],alpha=.4)
axes[0].set(title='Per-action normalized RMSE',xlabel='Action index (0-11 legs, 12-15 wheels)',ylabel='RMSE / training action std',xticks=range(16));axes[0].legend()
axes[1].set(title='Per-frame normalized RMSE distribution',xlabel='Normalized RMSE',ylabel='Cumulative fraction',xscale='log');axes[1].legend();axes[1].grid(alpha=.2)
axes[2].set(title='Leg target error: RMSE / p99 absolute',xticks=range(3),xticklabels=skills,ylabel='rad (solid: RMSE; pale: p99)')
fig.tight_layout();fig.savefig(a.output/'reconstruction.png',dpi=180);plt.close(fig)
(a.output/'reconstruction.json').write_text(json.dumps(report,indent=2));print(json.dumps({s:{k:report[s][k] for k in ['samples','normalized','leg_target_error_rad','wheel_target_error_rad_s']} for s in skills},indent=2))

(a.output/'tail_samples.json').write_text(json.dumps(tails,indent=2))
