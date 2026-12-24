"""Keep complete contiguous windows, with a fixed horizontal velocity command."""
from samples import read,SEEDS
import numpy as np

def windows(length=41, region='band', stride=None):
    batches=[]
    for seed in SEEDS:
        d=read(seed)
        t,e=np.where(d[region][100:1201-length])
        t+=100
        # A single run ID prevents re-entry after an intervening tile change.
        split=(d['cell'][1:]!=d['cell'][:-1])|d['done'][:-1]|(np.diff(d['cmd'][:,:,:2],axis=0)!=0).any(-1)
        run=np.vstack([np.zeros((1,240),int),split]).cumsum(0)
        last=t+length-1
        keep=(run[t,e]==run[last,e])&~d['done'][last,e]&(d['age'][t,e]>=10)
        t,e=t[keep],e[keep]
        next_start=np.zeros(240,int)
        valid=np.zeros(len(t),bool)
        for j,(time,env) in enumerate(zip(t,e)):
            if time>=next_start[env]:
                valid[j]=True
                next_start[env]=time+(length if stride is None else stride)
        t,e=t[valid],e[valid]
        times=t[:,None]+np.arange(length)
        worlds=e[:,None]
        X=d['action'][times,worlds]
        assert (d['cell'][times,worlds]==d['cell'][t,e,None]).all()
        assert not d['done'][times,worlds].any()
        index=np.column_stack((np.full(len(t),seed),t,e,d['y'][t,e]))
        command=d['cmd'][times,worlds]
        vel=d['vel'][times,worlds]
        batches.append((index,X,command,vel))
    return [np.concatenate(v) for v in zip(*batches)]
