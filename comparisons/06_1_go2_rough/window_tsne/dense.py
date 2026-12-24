"""Denser cross-map reference, windows may overlap within a map, never between maps."""
from cohort import windows,SEEDS,TIMES
from overlap import score, distances, PAIRS
import numpy as np
import json

def estimate(length,n,reps):
    idx,x,_,_=windows(length,stride=5)
    masks=[np.flatnonzero((idx[:,0]==s)&(idx[:,3]==i)) for s in SEEDS for i in range(6)]
    assert n<=min(map(len,masks))
    rng=np.random.default_rng(123)
    values=[]
    times=TIMES[TIMES<=20*(length-1)]
    for rep in range(reps):
        selection=np.stack([rng.choice(g,n,False) for g in masks]).reshape(3,6,n)
        folds=[]
        for j in range(3):
            ref=np.delete(selection,j,axis=0).transpose(1,0,2).ravel()
            query=selection[j].ravel()
            raw=x[ref].astype(float)
            sd=raw.std((0,1))
            mu=raw.mean((0,1))
            q=(x[query]-mu)/sd
            r=(raw-mu)/sd
            y=idx[query,3]
            dist=0.
            prev=0
            rows=[]
            for ms in times:
                end=1+ms//20
                dist=dist+distances(q[:,prev:end].reshape(len(q),-1),r[:,prev:end].reshape(len(r),-1))
                prev=end
                mixed,pairs=score(dist,y,n,True)
                rows.append(np.r_[mixed.mean(1),pairs])
            folds.append(rows)
        values.append(folds)
        print(length,rep,np.round(np.mean(folds,0)[:,2]*100,2),flush=True)
    return dict(ms=times,n=n,draws=values,mean=np.mean(values,(0,1)),by_map=np.mean(values,0))

if __name__=='__main__':
    d=dict(pairs=PAIRS,long=estimate(101,167,5),short=estimate(21,329,2))
    with open('dense.json','w') as f:
        json.dump(d,f,default=lambda a:np.asarray(a).tolist(),allow_nan=False)
