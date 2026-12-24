"""Compare support and conditional frequency with paired, command-balanced half samples."""
import csv
import numpy as np
from itertools import combinations
from pathlib import Path

names=['正阶梯','倒阶梯','方块','随机粗糙','正坡','倒坡']
pairs=list(combinations(range(6),2))
B=200

def save(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def tv(a,b):
    return .5*np.abs(a-b).sum(axis=-1)

def stats(d):
    return np.array([np.median(d),np.quantile(d,.95)]).round(6).tolist()

def split_by_command(cmd):
    rng=np.random.default_rng(123)
    order=np.stack([np.flatnonzero(cmd==k) for k in range(125)])
    ranks=rng.random((B,125,12)).argsort(-1)
    left=np.zeros((B,len(cmd)),dtype=float)
    ix=np.take_along_axis(order[None,:,:],ranks[:,:,:6],axis=2).reshape(B,-1)
    left[np.arange(B)[:,None],ix]=1
    assert np.all(left[:,order].sum(2)==6)
    return left

results=[]
overview=[]
half=[]
classes=[]
for k in (24,48,96,192):
    d=np.load(f'k{k}.npz')
    hits=d['trajectory_hist'].astype(float)
    tr=d['trajectories']
    counts=d['counts'].astype(float)
    assert np.array_equal(hits.sum(axis=1),counts)
    p=counts/12000
    left=split_by_command(d['command'])
    a=left@hits/6000
    b=(1-left)@hits/6000
    assert np.allclose((a+b)/2,p[:,None,:])
    within=tv(a,b)
    if k==48:
        # Select on half A and compare the same five categories on matched half B.
        top=np.argsort(-a[0],axis=1,kind="stable")[:,:5]
        rates=np.take_along_axis(b,top[None,:,:],axis=2).sum(axis=2)
        repeat=[]
        for split in range(B):
            repeat.append(dict(split=split,top5=" ".join(map(str,top[split])),
                               **{name:round(rates[i,split],7) for i,name in enumerate(names)}))
        save("heldout_top5.csv",repeat)
        print("Top 5 held-out split quantiles (5%,50%,95%)",np.quantile(rates,[.05,.5,.95],axis=1))
    for i,name in enumerate(names):
        med,q=stats(within[i])
        half.append(dict(K=k,terrain=name,median_same_half_TV=med,p95_same_half_TV=q))
        for c in range(k):
            classes.append(dict(K=k,terrain=name,category=c,frames=int(counts[i,c]),
                                trajectories=tr[i,c],frequency=round(p[i,c],7)))
    for t in (1,3,5):
        active=tr>=t
        jacc,cond,full=[],[],[]
        for i,j in pairs:
            common=active[i]&active[j]
            union=active[i]|active[j]
            ji=common.sum()/union.sum()
            mass=p[:,common].sum(1)
            u,v=p[i,common]/mass[i],p[j,common]/mass[j]
            delta=tv(u,v)
            total=tv(p[i],p[j])
            assert np.isclose(total,1-np.minimum(p[i],p[j]).sum())
            assert np.isclose(delta,(u-v)[u>v].sum())
            jacc.append(ji)
            cond.append(delta)
            full.append(total)
            cross=tv(a[i],b[j])
            cross_rev=tv(b[i],a[j])
            med,q=stats(np.r_[cross,cross_rev])
            results.append(dict(K=k,min_trajectories=t,terrain_A=names[i],terrain_B=names[j],
                                shared=common.sum(),union=union.sum(),jaccard=round(ji,6),
                                shared_mass_A=round(mass[i],6),shared_mass_B=round(mass[j],6),
                                TV_all=round(total,6),TV_shared=round(delta,6),
                                median_cross_half_TV=med,p95_cross_half_TV=q))
        common6=active.all(axis=0)
        union6=active.any(axis=0)
        overview.append(dict(K=k,min_trajectories=t,shared6=common6.sum(),union6=union6.sum(),
                             jaccard6=round(common6.sum()/union6.sum(),6),
                             min_pair_jaccard=round(min(jacc),6),median_pair_jaccard=round(np.median(jacc),6),
                             max_pair_jaccard=round(max(jacc),6),mean_pair_jaccard=round(np.mean(jacc),6),
                             median_TV_all=round(np.median(full),6),median_TV_shared=round(np.median(cond),6),
                             median_same_half_TV=stats(within)[0],p95_same_half_TV=stats(within)[1]))
        if t==3:
            print(overview[-1])
            print('6-way shared mass',p[:,common6].sum(1).round(4))

save('pairwise.csv',results)
save('robustness.csv',overview)
save('same_terrain.csv',half)
save('frequencies.csv',classes)
