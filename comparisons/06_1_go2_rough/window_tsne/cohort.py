"""One immutable batch of consecutive frames for every prefix length."""
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'action_order'))
from intervals import windows
from samples import read, SEEDS, NAMES, SLUGS, COLORS

TIMES = np.array([0,40,100,200,400,600,800,1000,1500,2000])
def batch(length=101):
    index,actions,cmd,vel=windows(length)
    assert np.all(cmd[:,:,:2]==cmd[:,:1,:2])
    assert np.isfinite(actions).all()
    if length==51:
        assert np.array_equal(index,np.load(HERE.parent/'action_order/windows.npz')['index'])
    for seed in SEEDS:
        d=read(seed)
        rows=index[index[:,0]==seed]
        t=rows[:,1,None]+np.arange(length)
        e=rows[:,2,None]
        assert not d['done'][t,e].any()
        assert (d['y'][t,e]==rows[:,3,None]).all()
        assert (d['cell'][t,e]==d['cell'][t[:,:1],e]).all()
        assert np.unique(t*240+e).size==t.size
    return index,actions.astype(np.float64)

def prefix(a,ms):
    assert ms%20==0 and ms<=20*(a.shape[1]-1)
    return a[:,:1+ms//20].reshape(len(a),-1)
