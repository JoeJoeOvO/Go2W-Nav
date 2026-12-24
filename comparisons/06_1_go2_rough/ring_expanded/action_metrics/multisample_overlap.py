"""Gotelli & Chao (2013), eqs. 35a-c, equal weights, empirical estimates."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import entr, rel_entr

def overlap(h):
    n = h.shape[0]
    p = h / h.sum(axis=1,keepdims=True)
    m = p.mean(axis=0)
    gamma = (h.sum(axis=0)>0).sum()
    alpha = (h>0).sum(axis=1).mean()
    c0 = (n-gamma/alpha)/(n-1)
    js = entr(m).sum()-entr(p).sum()/n
    c1 = 1-js/np.log(n)
    ss = np.square(p).sum()
    c2 = (np.square(p.sum(0)).sum()-ss)/((n-1)*ss)
    return np.array([c0,c1,c2,js/np.log(2)])

assert np.allclose(overlap(np.eye(6)),[0,0,0,np.log2(6)])
assert np.allclose(overlap(np.ones((6,12))),[1,1,1,0])
r=np.load('../expanded.npz')['records'].reshape(1500,8,6,-1)
assert np.array_equal(r[0,0,:,4],np.arange(6)) and (r[:,:,:,4]==np.arange(6)).all()
for col in (0,1,5,6):
    assert (r[:,:,:,col]==r[:,:1,:1,col]).all()
assert (r[:,:,:,3]==r[:,:1,:,3]).all() and (r[:,:,:,8]==1).all()
assert (np.bincount(r[:,0,0,5].astype(int))==12).all()
B=999
rows=[]
for k in (24,48,96,192):
    d=np.load(f'k{k}.npz')
    x=d['counts']
    assert (x.sum(1)==12000).all()
    h=d['trajectory_hist']
    assert np.array_equal(h.sum(1),x) and (h.sum(2)==8).all()
    values=overlap(x)
    p=x/12000
    assert np.isclose(values[1],1-rel_entr(p,p.mean(0)).sum()/6/np.log(6))
    assert np.isclose(values[2],1-6*np.square(p-p.mean(0)).sum()/(5*np.square(p).sum()))
    rng=np.random.default_rng(123)
    tr,block,cat=np.nonzero(h)
    freq=h[tr,block,cat].astype(float)
    null=[]
    for _ in range(B):
        perm=rng.random((1500,6)).argsort(1)
        ix=perm[block,tr]*k+cat
        sim=np.bincount(ix,weights=freq,minlength=6*k).reshape(6,k)
        assert (sim.sum(1)==12000).all() and np.array_equal(sim.sum(0),x.sum(0))
        null.append(overlap(sim))
    null=np.array(null)
    row={'K':k}
    for j,name in enumerate(['Sorensen_C06','Horn_C16','Morisita_Horn_C26','JS_bits_all']):
        row[name]=values[j]
        for q in (5,50,95):
            row[f'{name}_null_p{q}']=np.percentile(null[:,j],q)
    row['permutations']=B
    row['null_JS_ge_observed']=int((null[:,3]>=values[3]).sum())
    print(k,values,np.median(null,0),row['null_JS_ge_observed'])
    rows.append(row)
with Path('multisample_overlap.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
