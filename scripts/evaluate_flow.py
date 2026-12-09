"""Held-out joint/marginal diagnostics and common-space generated-sample checks."""
import argparse,sys,json,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.special import ndtr
from scipy.stats import kstest,chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from go2w_nav.terrain_free_loco.latent_flow import load_flow
from go2w_nav.terrain_free_loco.autoencoder import load_autoencoder
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--ae',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
torch.set_num_threads(4);rng=np.random.default_rng(147);flow,state=load_flow(a.run/'best.pt');ae,_=load_autoencoder(a.ae);assert hashlib.sha256(a.ae.read_bytes()).hexdigest()==state['config']['ae_sha256'];train=[];val=[];test=[]
for s in ['gait','climb','jump']:
 with np.load(a.run/f'{s}_latent.npz') as d:
  for seq,code in [(train,0),(val,1),(test,2)]:seq.append(d['latent'][d['split']==code].copy())
train=np.concatenate(train);val=np.concatenate(val);test=np.concatenate(test);dim=ae.latent_dim
mu=train.mean(0);eig,u=np.linalg.eigh(np.cov(train,rowvar=False));whitener=u/np.sqrt(eig)[None,:]
with torch.inference_mode():w=torch.cat([flow(b)[0] for b in torch.from_numpy(test).split(8192)]).numpy()
white=(test-mu)@whitener;standard=(test-mu)/train.std(0)
directions=rng.normal(size=(64,dim));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
def diagnostic(x):
 x=x[rng.choice(len(x),min(12000,len(x)),replace=False)];cdf=ndtr(x);corr=np.corrcoef(x,rowvar=False);off=corr[~np.eye(dim,dtype=bool)];proj=x@directions.T
 ks=[kstest(cdf[:,j],'uniform').statistic for j in range(dim)]
 # Same-sample dependence may affect interpretation; descriptive distinguishability, not a formal p-value.
 n=min(6000,len(x));normal=rng.normal(size=(n,dim));features=np.concatenate([x[:n],normal]);labels=np.r_[np.ones(n),np.zeros(n)];xt,xv,yt,yv=train_test_split(features,labels,test_size=.4,stratify=labels,random_state=42)
 clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=42).fit(xt,yt)
 return {'mean_abs':float(abs(x.mean(0)).mean()),'std_min_max':[float(x.std(0).min()),float(x.std(0).max())],'mean_abs_offdiag_corr':float(abs(off).mean()),'marginal_uniform_KS_mean':float(np.mean(ks)),'marginal_uniform_KS_max':float(np.max(ks)),'random_projection_gaussian_KS_mean':float(np.mean([kstest(proj[:,j],'norm').statistic for j in range(64)])),'radius_chi_squared_KS':float(kstest((x*x).sum(-1),chi2(df=dim).cdf).statistic),'classifier_vs_gaussian_accuracy':float(accuracy_score(yv,clf.predict(xv)))}
report={'ae_sha256':state['config']['ae_sha256'],'flow_epoch':state['epoch'],'distribution':{},'generation':{},'notes':['All statistics evaluated on held-out data; transforms fitted using training streams only.','Classifier accuracy 50% is indistinguishable to this classifier, not proof of equality. Temporal sample dependence means these are descriptive diagnostics, not calibrated significance tests.','Generated latent proximity and decoder outputs are offline diagnostics, not robot stability or skill preservation tests.','Original standardized and whitened baselines are Gaussianization baselines; CDF is applied to all for a common uniform diagnostic.']}
for name,x in [('original_standardized',standard),('whitening',white),('flow',w),('ideal_gaussian_control',rng.normal(size=w.shape))]:report['distribution'][name]=diagnostic(x);print(name,report['distribution'][name],flush=True)
ref=train[rng.choice(len(train),18000,replace=False)]
def nearest(x):
 with torch.inference_mode():return np.concatenate([(torch.cdist(torch.tensor(b,dtype=torch.float32),torch.from_numpy(ref)).min(-1).values/np.sqrt(dim)).numpy() for b in np.array_split(x,24)])
threshold=float(np.quantile(nearest(val[rng.choice(len(val),3000,replace=False)]),.95));report['common_original_latent_threshold']=threshold
base=rng.normal(size=(3000,dim)).astype('float32')
with torch.inference_mode():generated=flow.inverse(torch.from_numpy(base)).numpy()
whitened_gen=base@np.linalg.inv(whitener)+mu
queries={'real_test':test[rng.choice(len(test),3000,replace=False)],'original_tanh_std0.2':np.tanh(.2*base),'whitening_inverse_gaussian':whitened_gen,'flow_inverse_gaussian':generated}
for name,z in queries.items():
 dist=nearest(z)
 with torch.inference_mode():action=ae.decode(torch.tensor(z,dtype=torch.float32));back=ae.encode(action).numpy();action=action.numpy()
 report['generation'][name]={'near_train_fraction':float((dist<=threshold).mean()),'nearest_rms_p50_p95':np.quantile(dist,[.5,.95]).tolist(),'cycle_rms_p50_p95':np.quantile(np.sqrt(np.mean((back-z)**2,axis=1)),[.5,.95]).tolist(),'action_abs_p99':float(np.quantile(abs(action),.99)),'action_abs_max':float(abs(action).max()),'latent_outside_unit_cube_fraction':float((abs(z)>=1).any(-1).mean())}
 np.savez_compressed(a.output/f'{name}.npz',latent=z,action=action,nearest_distance=dist)
with torch.inference_mode():
 z=torch.from_numpy(test[:8192]);roundtrip=flow.inverse(flow(z)[0]);report['roundtrip_latent_max_abs']=float((roundtrip-z).abs().max());report['roundtrip_action_max_abs']=float((ae.decode(roundtrip)-ae.decode(z)).abs().max())
report['training']=json.loads((a.run/'training_report.json').read_text());(a.output/'report.json').write_text(json.dumps(report,indent=2));np.savez_compressed(a.output/'test_transformed.npz',original=test,gaussian_coordinates=w,uniform_coordinates=2*ndtr(w)-1)
fig,axes=plt.subplots(2,3,figsize=(15,8))
for col,(title,x) in enumerate([('Original standardized',standard),('Whitening',white),('Flow',w)]):
 c=2*ndtr(x)-1
 for j in range(dim):axes[0,col].hist(c[:,j],bins=40,range=(-1,1),density=True,histtype='step',alpha=.4)
 axes[0,col].axhline(.5,color='black',ls='--');axes[0,col].set(title=title+' -> Gaussian CDF',xlabel='u',ylabel='Density (uniform = 0.5)')
 axes[1,col].imshow(np.corrcoef(x,rowvar=False),vmin=-1,vmax=1,cmap='coolwarm');axes[1,col].set(title=title+' correlations',xlabel='Dimension',ylabel='Dimension')
fig.tight_layout();fig.savefig(a.output/'distribution.png',dpi=170)
print('FLOW_EVALUATION_OK',flush=True)
