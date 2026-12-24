"""Six-way set overlap and dispersion of frequencies on the joint intersection."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import entr

def scores(counts, support, threshold):
    valid = support>=threshold
    shared=valid.all(axis=0)
    union=valid.any(axis=0)
    assert shared.any()
    common=counts[:,shared].astype(float)
    weights=common.sum(1)
    probs=common/weights[:,None]
    mean=probs.mean(0)
    js=(entr(mean).sum()-entr(probs).sum()/6)/np.log(2)
    assert np.isclose(js,(probs*np.log2(probs/mean)).sum()/6)
    tv=np.abs(probs-mean).sum(1).mean()/2
    assert 0<=js<=np.log2(6) and 0<=tv<=1
    return dict(shared=int(shared.sum()),union=int(union.sum()),jaccard=shared.sum()/union.sum(),
                frames=int(weights.sum()),frame_share=weights.sum()/counts.sum(),
                min_frame_share=min(weights/counts.sum(1)),JS_bits=js,JS_normalized=js/np.log2(6),
                mean_TV_to_average=tv,common_mass=probs.min(0).sum())

records=np.load('../expanded.npz')['records'].reshape(1500,8,6,-1)
assert (records[:,:,:,4]==np.arange(6)).all()
for col in (0,1,5,6):
    assert (records[:,:,:,col]==records[:,:1,:1,col]).all()
assert (records[:,:,:,7]==np.arange(12,36,3)[None,:,None]).all()
assert (records[:,:,:,3]==records[:,:1,:,3]).all()
assert (records[:,:,:,8]==1).all()
rows=[]
B=500
for k in [24,48,96,192]:
    d=np.load(f'k{k}.npz')
    counts=d['counts']
    hist=d['trajectory_hist']
    support=d['trajectories']
    assert np.array_equal(hist.sum(axis=1),counts)
    assert np.array_equal((hist>0).sum(axis=1),support)
    assert (counts.sum(1)==12000).all()
    assert np.array_equal(records[:,0,0,5],d['command'])
    assert (np.bincount(d['command'])==12).all()
    rng=np.random.default_rng(123)
    # Sparse frame and trajectory incidence tables. Permute the six labels once per trajectory group.
    tr,block,cat=np.nonzero(hist)
    freq=hist[tr,block,cat].astype(float)
    null=[]
    for _ in range(B):
        shuffle=rng.random((1500,6)).argsort(axis=1)
        index=shuffle[block,tr]*k+cat
        h=np.bincount(index,weights=freq,minlength=6*k).reshape(6,k)
        s=np.bincount(index,minlength=6*k).reshape(6,k)
        assert np.array_equal(h.sum(0),counts.sum(0)) and (h.sum(1)==12000).all()
        null.append(scores(h,s,3))
    for t in (3,1,5):
        row=dict(K=k,minimum_trajectories=t,**scores(counts,support,t))
        if t==3:
            for metric in ['JS_bits','mean_TV_to_average','common_mass']:
                vals=[n[metric] for n in null]
                for quantile in (5,50,95):
                    row[f'shuffled_{metric}_p{quantile}']=np.percentile(vals,quantile)
            print(row,flush=True)
        rows.append(row)

with Path('six_terrain.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
