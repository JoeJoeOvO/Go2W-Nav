from pathlib import Path
import numpy as np

def load(seed,run):
    d=dict(np.load(f'map{seed}_run{run}.npz'))
    radius=np.abs(d['rel']).max(-1)
    assert (radius[0]<.51).all()
    cell=np.floor(d['xy']/8.+2.5).astype(int)
    same=(cell==d['cells'][None,:,:]).all(-1)
    d['ok']=np.logical_and.accumulate(same&~d['done'],axis=0)
    d['ring']=d['ok']&(radius>=1.6)&(radius<=2.8)
    d['group']=d['terrain']*125+d['cmd_id']
    assert (np.bincount(d['group'])==2).all()
    assert np.array_equal(d['grid'][tuple(d['cells'].T)],d['terrain'])
    assert not ((d['cmd']!=d['commands'][d['cmd_id']][None,:,:]).any(-1)&(d['elapsed']>=0)).any()
    return d

if __name__=='__main__':
 for seed in [42,43,44]:
    for run in [0,1,2]:
        if not Path(f'map{seed}_run{run}.npz').exists():continue
        d=load(seed,run)
        if run==0:
            print(seed,run,'direct',[(i,int(d['ok'][i].sum()),int((np.bincount(d['group'][d['ok'][i]],minlength=750)==0).sum())) for i in [70,95,120,130,140,145,150]])
        else:
            t=np.argmax(d['elapsed']==0,axis=0)
            print(seed,run,'entry frac',np.mean(t>0),np.percentile(t,[5,50,95]))
            print('eligible per approach',[(i,((d['elapsed']==i)&d['ring']).sum()) for i in [10,15,20,25,30,35,40,45,50]])
