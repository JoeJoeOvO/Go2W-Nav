"""Within-window lag and directed transition statistics at native 50 Hz."""
import json
import numpy as np
from intervals import windows
from samples import NAMES,SEEDS

def acf(x):
    z=x.astype(float)-x.mean(1,dtype=float,keepdims=True)
    out=[np.ones(len(x))]
    for lag in range(1,31):
        a,b=z[:,:-lag],z[:,lag:]
        dot=lambda u,v:np.einsum('ntd,ntd->n',u,v)
        out.append(dot(a,b)/np.maximum(np.sqrt(dot(a,a)*dot(b,b)),1.e-12))
    return np.stack(out,axis=1)

def state(x):
    # Diagonal contrast for thigh and calf, demeaned inside each trajectory.
    z=x.reshape(len(x),x.shape[1],3,4)[:,:,1:,:]@np.array([1.,-1.,-1.,1.])/2
    z-=z.mean(1,keepdims=True)
    return np.array([0,3,1,2])[2*(z[:,:,0]>0)+(z[:,:,1]>0)]

def transition(q,lag=1):
    return np.stack([(np.diff(q,axis=1)%4==k).sum(1) for k in range(4)],axis=1) if lag==1 else np.stack([
        ((q[:,lag:]-q[:,:-lag])%4==k).sum(1) for k in range(4)],axis=1)

def ratio(t):
    return t[...,1]/(t[...,1]+t[...,3]).clip(1e-12)

def stats(group,weights=None):
    if weights is None:
        weights=np.ones(len(group))
    weights=weights/weights.sum()
    avg=lambda x:weights@x[group]
    u=avg(r)
    ti=avg(t)
    low=np.argmin(u[6:16])+6
    high=np.argmax(u[16:26])+16
    return dict(n=len(group),rho=u,low_ms=20*low,high_ms=20*high,high_rho=u[high],
                rate=ratio(ti),adjacent=(ti[1]+ti[3])/ti.sum(),direction_40=ratio(avg(t2)),
                direction_100=ratio(avg(t5)),speed=avg(speed),error=avg(err))

def null_stats(mask,rng):
    # Independent permutations per trajectory, preserving every complete 12-D action.
    z=x[mask].astype(float)
    z-=z.mean(1,keepdims=True)
    labels=q[mask]
    rows=np.arange(len(labels))[:,None]
    rates=[]
    for rep in range(100):
        p=rng.permuted(np.broadcast_to(np.arange(z.shape[1]),labels.shape),axis=1)
        zz=z[rows,p]
        a,b=zz[:,:-20],zz[:,20:]
        dot=lambda u,v:np.einsum('ntd,ntd->n',u,v)
        rho=(dot(a,b)/np.maximum(np.sqrt(dot(a,a)*dot(b,b)),1.e-12)).mean()
        rates.append([rho,ratio(transition(labels[rows,p]).sum(0))])
    return np.quantile(rates,[.025,.5,.975],axis=0)

def bootstrap(g,rng):
    # Keep windows in each original simulator world together, stratify by map.
    sums=[]
    for seed in SEEDS:
        v=g[idx[g,0]==seed]
        _,b=np.unique(idx[v,2],return_inverse=True)
        count=b.max()+1
        a=np.zeros((count,4))
        np.add.at(a,b,np.column_stack([np.ones(len(v)),r[v,20],t[v,1],t[v,3]]))
        sums.append(a[rng.integers(0,count,(1000,count))].sum(1))
    m,s,f,b=sum(sums).T
    return np.quantile(np.column_stack([s/m,f/(f+b)]),[.025,.975],axis=0)

def match_weights():
    # Coarsened exact command matching: speed, quadrant, mean yaw sign.
    code=(np.digitize(speed,[.6,1.0])*8+4*(c[:,0,0]>0)+2*(c[:,0,1]>0)+(c[:,:,2].mean(1)>0))
    freq=np.bincount(code*6+y,minlength=24*6).reshape(24,6)
    w=freq.min(1)[code]/freq[code,y]
    return w, int(freq.min(1).sum())

if __name__=='__main__':
    idx,x,c,v=windows(51)
    y=idx[:,3]
    speed=np.linalg.norm(c[:,0,:2],axis=1)
    err=np.linalg.norm(c[:,:,:2]-v[:,:,:2],axis=2).mean(1)
    r=acf(x)
    q=state(x)
    t,t2,t5=[transition(q,k) for k in [1,2,5]]
    assert np.allclose(r,acf(x[:,::-1]))
    assert np.array_equal(transition(q[:,::-1]),t[:,[0,3,2,1]])
    w,matched=match_weights()
    rng=np.random.default_rng(123)
    print('matches',matched)
    results=[]
    for i,name in enumerate(NAMES):
        g=np.flatnonzero(y==i)
        assert len(g)>0
        world_stats=[stats(g[idx[g,0]==seed]) for seed in SEEDS]
        counts=np.bincount((q[g,:-1]*4+q[g,1:]).ravel(),minlength=16).reshape(4,4)
        d=dict(name=name,**stats(g),counts=counts,matched=stats(g,w[g]),by_map=world_stats,
               bootstrap=bootstrap(g,rng),null=null_stats(g,rng))
        results.append(d)
        print(name,len(g),'trough',d['low_ms'],'rebound',d['high_ms'],round(d['high_rho'],3),
              'rho400/dir/adj',np.round([d['rho'][20],d['rate'],d['adjacent']],3),
              'CI',d['bootstrap'].round(3).tolist(),'matched',np.round([d['matched']['rho'][20],d['matched']['rate']],3),
              'by map',np.round([[j['rho'][20],j['rate']] for j in world_stats],3).tolist(),flush=True)
    np.savez_compressed('windows.npz',index=idx,rho=r,states=q,matched_weights=w)
    with open('order.json','w') as fp:
        json.dump(dict(n=len(y),matched_mass_per_class=matched,terrain=results),fp,
                  default=lambda a:np.asarray(a).tolist(),ensure_ascii=False,indent=2,allow_nan=False)
