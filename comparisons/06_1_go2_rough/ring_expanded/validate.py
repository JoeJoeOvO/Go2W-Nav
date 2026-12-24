"""Audit the saved sample source, commands, projection, and region counts."""
from expand import OLD, load, seeds, frames, grid
from pathlib import Path
import os, hashlib, json
from PIL import Image
from figures import np, BASE, inside, REGIONS, cKDTree, GAP

sample=np.load('expanded.npz')
r=sample['records']
a=sample['action']
area=abs(r[:,15:17]).max(1)
labels=r[:,4].astype(int)
n=len(r)//6
assert n==12000
assert (np.bincount(labels)==n).all() and np.all((area>=1.6)&(area<=2.8))
assert (np.bincount((125*labels+r[:,5]).astype(int),minlength=750)==n//125).all()
assert np.array_equal(r[:,9:12],grid[r[:,5].astype(int)])
assert np.array_equal(a[:BASE],np.load(OLD/'ring_samples.npz')['action'])
assert np.array_equal(r[:BASE],np.load(OLD/'ring_samples.npz')['records'])
assert np.unique(r[:,:4],axis=0).shape[0]==len(r)
assert np.unique(r[:,[0,1,3]],axis=0).shape[0]==len(r)//8
cwd=Path.cwd()
digest=json.loads(Path('../metrics.json').read_text())['metadata']['sha256']
for seed in seeds:
    for run in range(1,9):
        try:
            if run<=2:
                os.chdir(OLD)
            d=load(seed,run)
        finally:
            os.chdir(cwd)
        meta=json.loads(str(d['meta']))
        assert meta['sha256']==digest==hashlib.sha256(Path(meta['checkpoint']).read_bytes()).hexdigest()
        which=(r[:,0]==seed)&(r[:,1]==run)
        t,e=r[which,2:4].astype(int).T
        assert np.array_equal(frames(d,seed,run,t,e),np.column_stack((r[which],a[which])))
        assert d['ring'][t,e].all()
        assert (np.floor(d['xy'][t,e]/8+2.5).astype(int)==d['cells'][e]).all()
print('Source, geography, command, old cohort, and model checks passed')
fixed=np.load('fixed_tsne.npz')
xy=fixed['xy'].astype(float)
orig=np.load(OLD/'ring_tsne.npz')['xy'].astype(float)
assert np.array_equal(xy[:BASE],orig)
pos=(xy-.5*(orig.max(0)+orig.min(0)))/(np.ptp(orig,axis=0).max()*1.06)
assert abs(pos).max()<=.65
keep=np.load('fixed_selection.npz')['keep']
stats=json.loads(Path('region_counts.json').read_text())
for j in range(6):
    kept=pos[keep&(labels==j)]
    tree=cKDTree(kept)
    assert tree.query(pos[labels==j])[0].max()<=GAP
    assert tree.query(kept,2)[0][:,1].min()>=GAP
    for name,rect in REGIONS.items():
        mask=inside(pos,rect)&(labels==j)
        assert mask.sum()==stats[name]['expanded'][j]
        assert mask[:BASE].sum()==stats[name]['original'][j]
        assert mask[BASE:].sum()==stats[name]['added'][j]
for name in ['stairs','fixed_compare','fixed_preference','fixed_range']:
    Image.open(name+'.png').verify()
print('Images, coordinates, coverage and counts passed')
