"""Fit one common t-SNE per cohort. Labels are never features."""
import sys
import numpy as np
from sklearn.manifold import TSNE
import sklearn
from samples import point_data

data=point_data()
for name in sys.argv[1:]:
    rng=np.random.default_rng(123)
    if name=='full':
        a=data
    elif name in ('balanced','balanced3000','band'):
        count=3000 if name=='balanced3000' else 700
        keep=(data[:,4]>0) if name=='band' else np.ones(len(data),bool)
        a=np.vstack([data[rng.choice(np.flatnonzero(keep&(data[:,3]==i)),count,replace=False)] for i in range(6)])
    else:
        raise ValueError(name)
    x=a[:,5:]
    z=(x-x.mean(0))/x.std(0).clip(1e-3)
    model=TSNE(n_components=2,perplexity=50,init='pca',learning_rate='auto',random_state=123,
               max_iter=1000,n_jobs=6,verbose=2)
    xy=model.fit_transform(z)
    assert np.isfinite(xy).all()
    np.savez_compressed(f'{name}.npz',xy=xy,index=a[:,:4].astype(int),band=a[:,4].astype(bool),
                        kl=model.kl_divergence_,iters=model.n_iter_+1,sklearn=sklearn.__version__)
    print(name,len(a),np.bincount(a[:,3].astype(int)),flush=True)
