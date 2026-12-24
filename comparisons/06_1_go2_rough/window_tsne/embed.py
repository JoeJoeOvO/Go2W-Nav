from cohort import batch, TIMES, prefix
from sklearn.manifold import TSNE
import sklearn
import numpy as np

import sys
from ring import positions
index,x=batch()
whole='--ring' in sys.argv
if whole:
    keep=positions(index).all(1)
    index,x=index[keep],x[keep]
mu=x.mean((0,1))
sd=x.std((0,1))
z=(x-mu)/sd
out=[]
kl=[]
for ms in TIMES:
    a=prefix(z,ms)
    model=TSNE(n_components=2,perplexity=50,learning_rate='auto',init='pca',
               max_iter=1000,random_state=123,n_jobs=3)
    coords=model.fit_transform(a)
    assert np.isfinite(coords).all()
    out.append(coords)
    kl.append(model.kl_divergence_)
    print(ms,a.shape,kl[-1],model.n_iter_+1,flush=True)
np.savez_compressed('ring_embedding.npz' if whole else 'embedding.npz',index=index,ms=TIMES,xy=np.stack(out),kl=kl,
                    mean=mu,scale=sd,sklearn=sklearn.__version__)
