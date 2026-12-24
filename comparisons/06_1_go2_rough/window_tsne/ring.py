"""Whole-window ring sensitivity check. Same reference count with and without restriction."""
from cohort import np,SEEDS,windows,read,TIMES,batch
from overlap import score,distances
import json

def positions(idx):
    band=[]
    for seed in SEEDS:
        rows=idx[idx[:,0]==seed]
        d=read(seed)
        t=rows[:,1,None]+np.arange(101)
        e=rows[:,2,None]
        band.append(d['band'][t,e])
    return np.vstack(band)

def run(eligible):
    n=40
    groups=[np.flatnonzero(eligible&(idx[:,0]==s)&(idx[:,3]==j)) for s in SEEDS for j in range(6)]
    counts=np.array([len(g) for g in groups]).reshape(3,6)
    assert counts.min()>=n
    rng=np.random.default_rng(123)
    out=[]
    for rep in range(30):
        chosen=np.stack([rng.choice(g,n,False) for g in groups]).reshape(3,6,n)
        folds=[]
        for j in range(3):
            ref=np.delete(chosen,j,axis=0).transpose(1,0,2).ravel()
            qi=chosen[j].ravel()
            a=x[ref].astype(float)
            sd=a.std((0,1))
            mu=a.mean((0,1))
            q=(x[qi]-mu)/sd
            r=(a-mu)/sd
            dist=0.
            prev=0
            rows=[]
            for ms in TIMES:
                end=1+ms//20
                dist+=distances(q[:,prev:end].reshape(len(q),-1),r[:,prev:end].reshape(len(r),-1))
                prev=end
                main,_=score(dist,idx[qi,3],n,False)
                rows.append(main.mean(1))
            folds.append(rows)
        out.append(folds)
    return dict(n=n,counts=counts,by_map=np.mean(out,0),mean=np.mean(out,(0,1)),draws=out)

if __name__=='__main__':
    band=positions(batch()[0])
    idx,x,_,_=windows(101,stride=5)
    result=dict(ms=TIMES,main_last=band[:,TIMES//20].mean(0),
                main_whole=np.minimum.accumulate(band,axis=1)[:,TIMES//20].mean(0),
                initial=run(np.ones(len(idx),bool)),whole=run(positions(idx).all(1)))
    print(result['main_whole'])
    for key in ('initial','whole'):
        print(key,result[key]['counts'],np.round(result[key]['mean']*100,2),result[key]['by_map'][:,:,2].round(3))
    with open('ring.json','w') as f:
        json.dump(result,f,default=lambda a:np.asarray(a).tolist(),allow_nan=False)
