"""Original Go2 actions and their time-local terrain identities."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (42,43,44)
NAMES = ['正阶梯','倒阶梯','方块','随机粗糙','正坡','倒坡']
SLUGS = ['pyramid_stairs','pyramid_stairs_inv','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv']
COLORS = ['#ce4230','#e89110','#774ac0','#00865e','#187fc4','#203448']

def read(seed):
    with np.load(ROOT/f'go2_{seed}.npz',allow_pickle=False) as f:
        d=dict(f)
    meta=json.loads(str(d['meta']))
    assert meta['names']==SLUGS and meta['seed']==seed and meta['dt']==.02
    assert meta['sha256']==json.loads((ROOT/'metrics.json').read_text())['metadata']['sha256']
    assert np.array_equal(d['age'][1:],np.where(d['done'][:-1],0,d['age'][:-1]+1))
    shape=np.array(d['grid'].shape)
    ij=np.floor(d['xy']/d['size']+shape/2).astype(int)
    ok=((ij>=0)&(ij<shape)).all(-1)
    cell=np.full(ok.shape,-1,int)
    cell[ok]=np.ravel_multi_index(ij[ok].T,shape)
    y=np.where(ok,d['grid'].ravel()[cell],-1)
    r=abs(d['xy']-(ij+.5-shape/2)*d['size']).max(-1)
    moving=np.linalg.norm(d['cmd'][:,:,:2],axis=-1)>=.2
    d.update(cell=cell,y=y,band=(r>=1.6)&(r<=2.8)&moving&ok,moving=moving&ok)
    return d

def point_data():
    rows=[]
    for seed in SEEDS:
        d=read(seed)
        t,e=np.where(d['y'][100::5]>=0)
        t=t*5+100
        rows.append(np.column_stack((np.full(len(t),seed),t,e,d['y'][t,e],d['band'][t,e],d['action'][t,e])))
    a=np.vstack(rows)
    assert len(a)==143776 and a[:,4].sum()==41807
    return a
