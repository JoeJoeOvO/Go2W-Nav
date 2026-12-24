"""Shared partitions of observed actions, independent of the t-SNE view."""
import numpy as np
from sklearn.cluster import KMeans

d = np.load('../expanded.npz')
x, r = d['action'], d['records']
assert x.shape == (72000,12) and np.isfinite(x).all()
assert (r[:,8]==1).all() and (d['counts']==96).all()
blocks = r.reshape(1500,8,6,-1)
assert (blocks[:,:,:,4]==np.arange(6)).all()
for c in (0,1,5,6):
    assert (blocks[:,:,:,c]==blocks[:,:1,:1,c]).all()
assert (blocks[:,:,:,3]==blocks[:,:1,:,3]).all()
assert (blocks[:,:,:,7]==np.arange(12,36,3)[None,:,None]).all()
assert np.unique(r[:,[0,1,3]],axis=0).shape[0]==9000
assert (np.bincount(blocks[:,0,0,5].astype(int))==12).all()
z=(x-x.mean(0))/x.std(0)
for k in (48,24,96,192):
    km=KMeans(n_clusters=k,n_init=5,random_state=123,algorithm='lloyd').fit(z)
    ids=km.labels_.reshape(1500,8,6)
    hits=np.zeros((6,1500,k),dtype=np.uint8)
    np.add.at(hits,(np.arange(6),np.arange(1500)[:,None,None],ids),1)
    assert (hits.sum(2)==8).all()
    count=hits.sum(1)
    trajectories=(hits>0).sum(1)
    print(k,'observed categories (1 / 3 / 5 trajectories):',[(trajectories>=t).sum(1).tolist() for t in [1,3,5]],flush=True)
    print('all terrains intersection',[(trajectories>=t).all(0).sum() for t in [1,3,5]],flush=True)
    np.savez_compressed(f'k{k}.npz',ids=ids,trajectory_hist=hits,counts=count,trajectories=trajectories,
                        centers=km.cluster_centers_*x.std(0)+x.mean(0),mean=x.mean(0),sd=x.std(0),
                        command=blocks[:,0,0,5].astype(int),maps=blocks[:,0,0,0].astype(int))
