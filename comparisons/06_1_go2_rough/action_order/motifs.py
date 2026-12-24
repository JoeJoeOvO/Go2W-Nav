"""Check true 3-action paths on the shared dictionary, without multiplying pair rates."""
import json
import numpy as np
from intervals import windows
from scipy.spatial.distance import cdist

idx,x,c,v=windows(51)
m=json.load(open('transitions.json'))['12']
s=np.array(m['sigma'])
lab=cdist(x.reshape(-1,12)/s,np.array(m['centers'])/s).argmin(1).reshape(len(idx),51)
rng=np.random.default_rng(123)
result={}
for j in range(6):
    a=lab[idx[:,3]==j]
    count=np.bincount((a[:,:-5]*12+a[:,5:]).ravel(),minlength=144).reshape(12,12)
    assert np.array_equal(count,m['counts'][j])
    def triples(b):
        code=b[:,:-10]*144+b[:,5:-5]*12+b[:,10:]
        return np.bincount(code.ravel(),minlength=1728).reshape(12,12,12)
    obs=triples(a)
    null=np.stack([triples(rng.permuted(a,axis=1)) for _ in range(100)])
    vals=[]
    for key in [(11,9,8),(8,9,11),(9,8,11),(9,10,10)]:
        mid=obs[:,9,:].sum() if key[1]==9 else obs[9].sum()
        rand=null[:,:,9,:].sum((1,2)) if key[1]==9 else null[:,9].sum((1,2))
        vals.append([int(obs[key]),int(mid),round(100*obs[key]/mid,2),round(100*np.mean(null[(slice(None),)+key]/rand),2)])
    print(j,vals)
    result[j]=dict(zip(['L-A-B','B-A-L','A-B-L','A-C-C'],vals))
with open('motifs.json','w') as f:
    json.dump(result,f,indent=2)
