"""Build a nested, command-matched ring cohort. Run from ring_expanded."""
import sys, os
from pathlib import Path
from collections import Counter
import numpy as np
OLD = Path('../cmd_grid')
sys.path.insert(0, str(OLD.resolve()))
from select_grid import load, frames, seeds, grid, columns

def collect(last_run):
    data = np.load(OLD/'ring_samples.npz')
    original = np.column_stack((data['records'],data['action']))
    oldkeys = {tuple(map(int,r[[0,1,3]])) for r in original}
    pool = [[] for _ in grid]
    oldcheck = []
    for seed in seeds:
        ref = np.load(OLD/f'map{seed}_run1.npz')
        for run in range(1,last_run+1):
            loc = OLD if run<=2 else Path('.')
            if not (loc/f'map{seed}_run{run}.npz').exists(): continue
            cwd = Path.cwd()
            try:
                os.chdir(loc)
                d = load(seed,run)
            finally:
                os.chdir(cwd)
            for k in ['grid','difficulty','commands','meta']:
                assert np.array_equal(d[k],ref[k]),(seed,run,k)
            env = np.argsort(d['group'] + 750*d['replicate']).reshape(2,6,125)
            for rep in (0,1):
                pos = env[rep]
                start = (d['elapsed']==0).argmax(0)[pos]
                t = start[:,:,None] + np.arange(12,36,3)
                e = np.broadcast_to(pos[:,:,None],t.shape)
                tt = np.minimum(t,len(d['action'])-1)
                ok = (d['ring'][tt,e] & (d['elapsed'][tt,e]==np.arange(12,36,3))).all((0,2))
                for j in np.flatnonzero(ok):
                    a = frames(d,seed,run,t[:,j].T.ravel(),e[:,j].T.ravel())
                    if (seed,run,int(pos[0,j])) in oldkeys:
                        oldcheck.append(a)
                    else:
                        pool[j].append(a)
    def sorted_rows(x):
        return x[np.lexsort(x[:,:4].T)]
    assert np.array_equal(sorted_rows(np.vstack(oldcheck)),sorted_rows(original))
    return original,pool


def attributes(r):
    return int(r[0]),int((r[1]-1)%2*2 + r[6])


def select(old,pool,n):
    rng = np.random.default_rng(123)
    extra = []
    for j,group in enumerate(pool):
        # Prioritize underrepresented maps and approach directions within a command.
        used = [attributes(r) for r in old[old[:,5]==j][::48]]
        assert len(used)==3
        for _ in range(n-3):
            maps,dirs = map(Counter,zip(*used))
            def score(i):
                m,d = attributes(group[i][0])
                return (maps[m]+dirs[d],used.count((m,d)),rng.random())
            picked = group.pop(min(range(len(group)),key=score))
            extra.append(picked)
            used.append(attributes(picked[0]))
    x = np.vstack([old]+extra)
    assert np.array_equal(x[:18000],old)
    assert x.shape==(n*6000,29) and len(np.unique(x[:,:4],axis=0))==len(x)
    assert np.isfinite(x).all() and (x[:,8]==1).all()
    assert np.array_equal(x[:,9:12],grid[x[:,5].astype(int)])
    assert np.all(x[:,4].reshape(-1,6)==np.arange(6))
    for c in (0,1,5,6,7,9,10,11):
        col = x[:,c].reshape(-1,6)
        assert (col==col[:,:1]).all()
    dist = abs(x[:,15:17]).max(1)
    assert dist.min()>=1.6 and dist.max()<=2.8
    counts = np.bincount((125*x[:,4]+x[:,5]).astype(int)).reshape(6,125)
    assert np.all(counts==8*n)
    assert (x[:,7].reshape(-1,8,6)[:,:,0]==np.arange(12,36,3)).all()
    print('total',len(x),'per terrain',len(x)//6,'per command',8*n,'distance',dist.min(),dist.max())
    print('distinct action vectors',len(np.unique(x[:,17:],axis=0)))
    print('seed',Counter(x[:,0]),'run',Counter(x[:,1]))
    np.savez_compressed('expanded.npz',fields=columns,records=x[:,:17],action=x[:,17:],commands=grid,counts=counts)


if __name__=='__main__':
    old,pool=collect(int(sys.argv[1]))
    available = np.array(list(map(len,pool)))+3
    print('eligible range',available.min(),available.max(),'limiting commands:',np.argsort(available)[:8],np.sort(available)[:8])
    if len(sys.argv)>2:
        n=int(sys.argv[2])
        assert available.min()>=n
        select(old,pool,n)
