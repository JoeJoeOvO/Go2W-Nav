from select_grid import *
import csv
from itertools import combinations
import hashlib
from PIL import Image
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

names=['正阶梯','倒阶梯','方块','随机粗糙','正坡','倒坡']
def verify(key):
    sample=np.load(key+'_samples.npz')
    rec=sample['records']
    x=sample['action']
    labels=rec[:,4].astype(int)
    for seed in seeds:
        for run in ([0] if key=='direct' else [1,2]):
            d=load(seed,run)
            meta=json.loads(str(d['meta']))
            assert meta['sha256']==hashlib.sha256(Path(meta['checkpoint']).read_bytes()).hexdigest()
            use=(rec[:,0]==seed)&(rec[:,1]==run)
            t,e=rec[use,2:4].astype(int).T
            assert np.array_equal(frames(d,seed,run,t,e),np.column_stack((rec[use],x[use])))
            assert np.all(d['grid'][tuple(np.floor(d['xy'][t,e]/8+2.5).astype(int).T)]==labels[use])
            if key=='ring': assert d['ring'][t,e].all()
    assert np.array_equal(rec[:,9:12].reshape(-1,6,3),np.repeat(rec[::6,9:12,None],6,axis=2).transpose(0,2,1))
    with open(key+'_counts.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['vx_m_s','vy_m_s','yaw_rad_s',*names])
        for j,a in enumerate(grid):
            n=np.bincount(labels[rec[:,5]==j],minlength=6)
            assert (n==24).all()
            w.writerow([*a,*n])
    # Compare frequencies in the original 12-D space, not on the t-SNE coordinates.
    z=(x-x.mean(0))/x.std(0)
    result={}
    for k in (12,24,48):
        km=KMeans(n_clusters=k,n_init=10,random_state=123).fit(z)
        hist=np.stack([np.bincount(km.labels_[labels==i],minlength=k) for i in range(6)])
        tv=cdist(hist/3000,hist/3000,metric='cityblock')*.5
        result[k]=dict(counts=hist,total_variation=tv,centres=km.cluster_centers_*x.std(0)+x.mean(0))
        print(key,k,'boxes/rough',round(tv[2,3],4),'stairs/rough',round(tv[0,3],4),'stairs pair',round(tv[0,1],4))
    Path(key+'_preference.json').write_text(json.dumps(result,default=lambda a:a.tolist(),indent=2))
    print('ring share',rec[:,8].mean(),'speed err',np.linalg.norm(rec[:,9:11]-rec[:,12:14],axis=1).reshape(-1,6).mean(0))
    print('row counts',np.bincount(labels),'cmd',np.unique(rec[:,9:12],axis=0).shape)
    for p in Path(key).glob('*.png'): Image.open(p).verify()
    assert len(list(Path(key).glob('*.png')))==9
    assert np.isfinite(np.load(key+'_tsne.npz')['xy']).all()

if __name__=='__main__':
    for key in sys.argv[1:]: verify(key)
