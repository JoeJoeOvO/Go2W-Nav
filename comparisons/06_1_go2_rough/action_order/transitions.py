"""Shared action clusters and their directed, within-tile, 100 ms transitions."""
import json
import numpy as np
from sklearn.cluster import KMeans
from intervals import windows
from samples import SEEDS

def counts(labels,k):
    codes=labels[:,:-5]*k+labels[:,5:]
    return np.bincount(codes.ravel(),minlength=k*k).reshape(k,k)

def probability(n):
    return n/n.sum(1,keepdims=True).clip(min=1)

def tv(p,q):
    return .5*abs(p-q).sum(-1)

if __name__=='__main__':
    idx,x,c,v=windows(51)
    with np.load('windows.npz') as data:
        assert np.array_equal(idx,data['index'])
    y=idx[:,3]
    # Fit with each terrain contributing equal weight.
    flat=x.astype(float).reshape(-1,12)
    w=np.repeat(1./np.bincount(y)[y],51)
    w/=w.mean()
    mu=np.average(flat,axis=0,weights=w)
    sigma=np.sqrt(np.average((flat-mu)**2,axis=0,weights=w))
    z=(flat-mu)/sigma
    all_stats={}
    for k in [12,8,16]:
        rng=np.random.default_rng(123)
        km=KMeans(n_clusters=k,random_state=123,n_init=5).fit(z,sample_weight=w)
        labels=km.labels_.reshape(len(idx),51)
        n=np.stack([counts(labels[y==i],k) for i in range(6)])
        share=n.sum(2)/n.sum((1,2))[:,None]
        common=int(share.min(0).argmax())
        forward=np.stack([probability(m) for m in n])
        backward=np.stack([probability(m.T) for m in n])
        # Mean total variation between destination and predecessor laws, weighted by start frequency.
        asym=(tv(forward,backward)*share).sum(1)
        pair=np.zeros((6,6))
        for i in range(6):
            for j in range(6):
                overlap=np.minimum(share[i],share[j])
                pair[i,j]=np.average(tv(forward[i],forward[j]),weights=overlap)
        bymap=np.array([[counts(labels[(y==i)&(idx[:,0]==s)],k) for i in range(6)] for s in SEEDS])
        assert np.array_equal(bymap.sum(0),n)
        null=[]
        destinations=[]
        # Conditional on each window's exact action counts, the expected next
        # label after a random permutation is sampling without replacement.
        bins=np.stack([(labels==a).sum(1) for a in range(k)],axis=1)
        expected=np.stack([bins[y==j].T@bins[y==j]-np.diag(bins[y==j].sum(0))
                           for j in range(6)])
        random_fwd=np.stack([probability(mat) for mat in expected])

        for _ in range(100):
            perm=rng.permuted(labels,axis=1)
            cts=[counts(perm[y==i],k) for i in range(6)]
            destinations.append([probability(m)[common] for m in cts])
            null.append([(tv(probability(m),probability(m.T))*m.sum(1)/m.sum()).sum() for m in cts])
        out=dict(shuffle_expected=random_fwd,shuffle_common_interval=np.quantile(destinations,[.025,.975],axis=0),
                 conditional_excess=forward-random_fwd,mu=mu,sigma=sigma,centers=km.cluster_centers_*sigma+mu,common=common,
                 counts=n,by_map=bymap,share=share,forward=forward,backward=backward,asym=asym,
                 null=np.quantile(null,[.025,.5,.975],axis=0),pair=pair)
        all_stats[k]=out
        print(k,'asym',asym.round(3),'null',out['null'][1].round(3),'tv',pair.round(2),flush=True)
        if k==12:
            print('common',common,share[:,common],n[:,common].sum(1),'forward',forward[:,common].round(2),
                  'back',backward[:,common].round(2),flush=True)
    with open('transitions.json','w') as f:
        json.dump(all_stats,f,default=lambda a:np.asarray(a).tolist(),allow_nan=False)
