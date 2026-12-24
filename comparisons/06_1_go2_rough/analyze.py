"""Position-labelled 12D Go2 actions. All arrays are time x world x channel."""
from pathlib import Path
import json
import numpy as np
from sklearn.neighbors import NearestNeighbors

def load(seed):
    with np.load(f'go2_{seed}.npz',allow_pickle=False) as data:
        d=dict(data)
    m=json.loads(str(d['meta']))
    assert m['seed']==seed and m['dt']==.02 and d['action'].shape==(1200,240,12)
    assert np.array_equal(d['done'],d['timeout']|d['contact'])
    assert np.array_equal(d['age'][1:],np.where(d['done'][:-1],0,d['age'][:-1]+1))
    grid=d['grid']
    size=d['size']
    def label(xy):
        ij=np.floor(xy/size+np.array(grid.shape)/2).astype(int)
        valid=((ij>=0)&(ij<grid.shape)).all(-1)
        i,j=ij[valid].T
        y=np.full(valid.shape,-1)
        y[valid]=grid[i,j]
        r=np.max(abs(xy-(ij+.5-np.array(grid.shape)/2)*size),axis=-1)
        return y,r
    y,r=label(d['xy'])
    origin,_=label(d['origin'])
    assert (origin>=0).all()
    E=np.linalg.norm(d['cmd'][:,:,:2]-d['vel'][:,:,:2],axis=-1)
    moving=np.linalg.norm(d['cmd'][:,:,:2],axis=-1)>=.2
    sample=np.zeros_like(y,bool)
    sample[100::5]=True
    valid=sample&(y>=0)
    band=(r>=1.6)&(r<=2.8)&moving
    # no physical termination in next 0.5 s and no reset before that horizon
    safe=np.zeros_like(valid)
    safe[:-24]=~np.lib.stride_tricks.sliding_window_view(d['done'],25,axis=0).any(-1)
    masks=dict(all=valid,moving=valid&moving,band=valid&band,tracking=valid&band&(E<=.3)&safe)
    stats=dict(seed=seed,tiles=np.bincount(grid.ravel(),minlength=6),frames=y.size,
               contacts=d['contact'].sum(),timeouts=d['timeout'].sum(),
               out_of_map=(sample&~valid).sum(),changed_family=(valid&(y!=origin)).sum(),
               xy_err=np.array([E[y==k].mean() for k in range(6)]),
               frame_count=np.array([(y==k).sum() for k in range(6)]),
               by_family_contact=np.bincount(y[d['contact']]+1,minlength=7),
               outside_frames=(y<0).sum(),
               counts={k:np.bincount(y[v],minlength=6) for k,v in masks.items()})
    return m,stats,{k:[np.column_stack((d['action'][v&(y==j)],d['cmd'][v&(y==j)])) for j in range(6)] for k,v in masks.items()}

def balanced(groups,n,rng):
    return np.vstack([x[rng.choice(len(x),n,replace=False)] for x in groups]).astype(float)
def score(ref,query=None):
    train=ref[:,:12]
    mean=train.mean(0)
    std=train.std(0).clip(1e-3)
    standard=(train-mean)/std
    design=np.column_stack([np.ones(len(ref)),ref[:,12:]])
    coeff=np.linalg.lstsq(design,standard,rcond=None)[0]
    resid=standard-design@coeff
    scale=resid.std(0).clip(1e-3)
    def knn(X,Q):
        kn=NearestNeighbors(n_neighbors=20,algorithm='brute').fit(X)
        idx=kn.kneighbors(Q,return_distance=False)
        t=np.repeat(np.arange(6),len(X)//6)[idx]
        mat=(t.reshape(6,-1,1)==np.arange(6)).mean(1)
        return 1-np.trace(mat)/6,mat
    if query is None:
        z=q=None
    else:
        z=(query[:,:12]-mean)/std
        q=(z-np.column_stack([np.ones(len(z)),query[:,12:]])@coeff)/scale
    mix,mat=knn(standard,z)
    adj,adjmat=knn(resid/scale,q)
    return np.array([mix,adj]),mat,adjmat

def hist_overlap(X):
    # Same pooled quantile bin boundaries for all six groups within each joint.
    H=[]
    for col in X[:,:12].T:
        edges=np.quantile(col,np.linspace(0,1,31))
        hist=np.stack([np.histogram(x,bins=edges)[0]/len(x) for x in col.reshape(6,-1)])
        H.append(np.minimum(hist[:,None,:],hist[None,:,:]).sum(-1))
    return np.array(H)
def plain(v):
    return np.asarray(v).tolist()
if __name__=='__main__':
    seeds=[42,43,44]
    meta,stats,groups=zip(*(load(i) for i in seeds))
    assert len({m['sha256'] for m in meta})==1
    out=dict(metadata=meta[0],runs=stats)
    common=min(700,min(len(y) for x in groups for z in x.values() for y in z))
    for name in groups[0]:
        g=[x[name] for x in groups]
        n=common
        print(name,n,flush=True)
        data=[balanced(x,n,np.random.default_rng(123)) for x in g]
        within=np.array([score(x)[0] for x in data])
        cross=[]
        for i,x in enumerate(data):
            ref=np.vstack([np.vstack([z.reshape(6,n,15)[j] for l,z in enumerate(data) if i!=l]) for j in range(6)])
            cross.append(score(ref,x))
        pooled=[np.vstack([x[j] for x in g]) for j in range(6)]
        h=hist_overlap(np.stack(data).reshape(3,6,n,15).transpose(1,0,2,3).reshape(-1,15))
        # Equal weighting across terrain classes. Repeated draws measure sampling sensitivity only.
        rep=[score(balanced(pooled,min(700,min(map(len,pooled))),np.random.default_rng(r))) for r in range(123,143)]
        out[name]=dict(n=n,within=within,held_out=[x[0] for x in cross],
                       held_out_matrix=np.mean([x[1] for x in cross],0),
                       histogram_by_joint=h,overlap=h.mean(0),pooled_n=min(700,min(map(len,pooled))),
                       pooled=[x[0] for x in rep],matrix=np.mean([x[1] for x in rep],0))
        print('within',within,'held',np.array([x[0] for x in cross]),'hist',h.mean(0).round(3),'pool',np.mean(out[name]['pooled'],0),flush=True)
    Path('metrics.json').write_text(json.dumps(out,default=plain,indent=2,allow_nan=False)+'\n')
