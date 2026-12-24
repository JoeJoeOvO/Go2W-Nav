"""Build frame-matched cohorts from the synchronized policy trajectories."""
import sys, json, numpy as np
from pathlib import Path
from itertools import product
from inspect_grid import load

seeds=[42,43,44]
grid=np.array(list(product(np.linspace(-1,1,5),repeat=3)))
columns='seed run step world terrain cmd_id copy elapsed ring vx vy yaw measured_x measured_y measured_yaw rel_x rel_y'.split()
def frames(d,seed,run,t,e):
    assert np.all(d['ok'][t,e])
    assert np.all(d['elapsed'][t,e]>=0)
    return np.column_stack([np.full(len(t),seed),np.full(len(t),run),t,e,d['terrain'][e],
            d['cmd_id'][e],d['replicate'][e],d['elapsed'][t,e],d['ring'][t,e],
            d['cmd'][t,e],d['vel'][t,e],d['rel'][t,e],d['action'][t,e]])

def direct():
    rows=[]
    changes=[]
    for seed in seeds:
        d=load(seed,0)
        env=np.argsort(d['group']+750*d['replicate']).reshape(2,6,125)
        # If both replicates fail, move the eight instants for that command and map
        # earlier together for all terrains, never filling from another command.
        last=d['ok'][:,env].all(2).any(1).sum(0)-1
        times=np.linspace(60,np.minimum(last,144),8).round().astype(int)
        assert (np.diff(times,axis=0)>0).all()
        print('shortened',seed,np.flatnonzero(last<144),last[last<144])
        for k in range(8):
            preferred=(np.arange(125)+seed+k)%2
            ok=d['ok'][times[k][None,None,:],env].all(1)
            for j in range(125):
                step=times[k,j]
                rep=preferred[j]
                if not ok[rep,j]:
                    rep=1-rep
                    changes.append((seed,step,j))
                assert ok[rep,j],(seed,j,step)
                rows.append(frames(d,seed,0,np.full(6,step),env[rep,:,j]))
    print('alternate replicate used',changes)
    return np.vstack(rows)

def approaches(seeds):
    pools={}
    for seed in seeds:
        for run in (1,2):
            d=load(seed,run)
            env=np.argsort(d['group']+750*d['replicate']).reshape(2,6,125)
            for rep in (0,1):
                pos=env[rep]
                start=(d['elapsed']==0).argmax(0)[pos]
                t=start[:,:,None]+np.arange(12,36,3)
                e=np.broadcast_to(pos[:,:,None],t.shape)
                tt=np.minimum(t,len(d['action'])-1)
                eligible=(d['ring'][tt,e]&(d['elapsed'][tt,e]==np.arange(12,36,3))).all((0,2))
                for j in np.flatnonzero(eligible):
                    a=frames(d,seed,run,t[:,j].T.ravel(),e[:,j].T.ravel())
                    pools[seed,2*(run-1)+rep,j]=a
    return pools

def ring():
    pools=approaches(seeds)
    rng=np.random.default_rng(123)
    chosen=[]
    for j in range(125):
        keys=[key for key in pools if key[2]==j]
        rng.shuffle(keys)
        assert len(keys)>=3,(j,len(keys))
        selected=[]
        for seed in rng.permutation(seeds):
            one=[key for key in keys if key[0]==seed]
            if one:
                selected.append(one[0])
        selected.extend([key for key in keys if key not in selected][:3-len(selected)])
        for key in selected:
            chosen.append(pools[key])
    return np.vstack(chosen)

def save(name,x):
    assert x.shape==(18000,len(columns)+12)
    assert len(np.unique(x[:,:4],axis=0))==len(x)
    assert (x[:,4].reshape(-1,6)==np.arange(6)).all()
    for col in (0,1,5,6,7,9,10,11):
        mat=x[:,col].reshape(-1,6)
        assert (mat==mat[:,0,None]).all()
    assert (x[:,9:12]==grid[x[:,5].astype(int)]).all()
    counts=np.bincount((125*x[:,4]+x[:,5]).astype(int)).reshape(6,125)
    assert (counts==24).all()
    if name=='ring':
        assert x[:,8].all()
    np.savez_compressed(name+'_samples.npz',fields=columns,records=x[:,:-12],action=x[:,-12:],commands=grid)
    err=np.linalg.norm(x[:,9:11]-x[:,12:14],axis=1)
    print(name,'frame count',len(x),'ring by terrain',x[:,8].reshape(-1,6).mean(0),
          'maps',np.unique(x[:,0],return_counts=True),'mean speed error',err.reshape(-1,6).mean(0))

if __name__=='__main__':
    for name in sys.argv[1:]:
        save(name,dict(direct=direct,ring=ring)[name]())
