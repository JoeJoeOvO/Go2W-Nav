"""Cross-map, class-balanced Euclidean neighbourhoods; no inference on t-SNE."""
from cohort import batch, SEEDS, TIMES, prefix
from itertools import combinations
import json
import numpy as np

KS=[5,10,20]
PAIRS=list(combinations(range(6),2))

def distances(q,r):
    return ((q*q).sum(1)[:,None]+(r*r).sum(1)[None,:]-2*(q@r.T))

def score(d,y,n,pairs):
    # Columns are grouped by terrain. Each class includes n examples per reference map.
    top=np.argpartition(d,19,axis=1)[:,:20]
    near=top[np.arange(len(y))[:,None],np.argsort(np.take_along_axis(d,top,1),axis=1)]//(2*n)
    mix=near!=y[:,None]
    means=np.array([[mix[y==c,:k].mean() for c in range(6)] for k in KS])
    if not pairs:
        return means, None
    by_pair=[]
    v=d.reshape(len(y),6,2*n)
    for i,j in PAIRS:
        keep=(y==i)|(y==j)
        dist=v[keep][:,[i,j]].reshape(keep.sum(),4*n)
        nb=np.argpartition(dist,19,axis=1)[:,:20]
        cross=(nb>=2*n)!=(y[keep,None]==j)
        by_pair.append(.5*(cross[y[keep]==i].mean()+cross[y[keep]==j].mean()))
    return means,by_pair

def evaluate(length,n,reps,controls):
    idx,x=batch(length)
    terrain=idx[:,3]
    times=TIMES[TIMES<=20*(length-1)]
    counts=np.array([np.bincount(terrain[idx[:,0]==s],minlength=6) for s in SEEDS])
    assert counts.min()>=n
    many=[]
    for seed in SEEDS:
        rng=np.random.default_rng(123+seed)
        alt=np.random.default_rng(456+seed)
        query=idx[:,0]==seed
        y=terrain[query]
        # Use the same joint scales across times, fitted on other maps only.
        mu=x[~query].mean((0,1))
        sd=x[~query].std((0,1))
        z=(x-mu)/sd
        groups=[np.flatnonzero((idx[:,0]==s)&(terrain==c))
                for c in range(6) for s in SEEDS if s!=seed]
        q=z[query]
        out=[]
        for _ in range(reps):
            ref=np.concatenate([rng.choice(g,n,replace=False) for g in groups])
            r=z[ref]
            results=[]
            d=0.
            prev=0
            for ms in times:
                end=1+ms//20
                # Squared distances add over consecutive, unskipped action frames.
                d=d+distances(q[:,prev:end].reshape(len(q),-1),r[:,prev:end].reshape(len(r),-1))
                prev=end
                main,pair=score(d,y,n,controls)
                row=dict(main=main,pair=pair)
                if controls:
                    if ms:
                        def shuffled(v):
                            ix=alt.permuted(np.broadcast_to(np.arange(end),(len(v),end)),axis=1)
                            return v[np.arange(len(v))[:,None],ix].reshape(len(v),-1)
                        null=distances(shuffled(q),shuffled(r))
                        final=distances(q[:,end-1],r[:,end-1])
                        row['shuffled']=score(null,y,n,False)[0]
                        row['last']=score(final,y,n,False)[0]
                    else:
                        row['shuffled']=row['last']=main
                results.append(row)
            out.append(results)
        keys=['main','pair','shuffled','last'] if controls else ['main']
        many.append({k:np.array([[r[k] for r in rep] for rep in out]) for k in keys})
        print('fold',seed,length,n,np.round(many[-1]['main'][:,:,2,:].mean((0,2))*100,2),flush=True)
    res=dict(ms=times,counts=counts,n=n,reps=reps)
    for k in keys:
        a=np.stack([m[k] for m in many])
        res[k]=dict(mean=a.mean((0,1)),maps=a.mean(1),draws=a.mean(0))
        if k!='pair':
            print(k, np.round(res[k]['mean'].mean(-1).T*100,2),flush=True)
    return res

if __name__=='__main__':
    out=dict(k=KS,pairs=PAIRS,seeds=SEEDS)
    out['two_seconds']=evaluate(101,18,30,True)
    out['one_second']=evaluate(51,18,20,False)
    out['larger_reference']=evaluate(51,40,20,False)
    with open('metrics.json','w') as f:
        json.dump(out,f,default=lambda a:np.asarray(a).tolist(),allow_nan=False)
