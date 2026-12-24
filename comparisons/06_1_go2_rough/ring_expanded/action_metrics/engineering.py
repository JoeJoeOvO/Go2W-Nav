"""Six-way Jaccard, mutual information in bits, and map-held-out classification."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import rel_entr
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import mutual_info_score, confusion_matrix, accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

data=np.load('../expanded.npz')
r,x=data['records'],data['action']
y=r[:,4].astype(int)
maps=r[:,0].astype(int)
assert np.all(np.bincount(y)==12000) and x.shape==(72000,12)
assert np.all(r[:,8]==1) and np.all(np.bincount(125*y+r[:,5].astype(int))==96)
def write(name,rows):
    with Path(name).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

results=[]
for k in (24,48,96,192):
    d=np.load(f'k{k}.npz')
    ids=d['ids'].reshape(-1)
    h=np.bincount(k*y+ids,minlength=6*k).reshape(6,k)
    assert np.array_equal(h,d['counts'])
    use=(h>0).all(0)
    union=(h>0).any(0)
    mi=mutual_info_score(y,ids)/np.log(2)
    p=h/h.sum(axis=1,keepdims=True)
    assert np.isclose(mi,rel_entr(p,p.mean(0)).sum()/6/np.log(2))
    q=h[:,use]/h[:,use].sum(axis=1,keepdims=True)
    js=rel_entr(q,q.mean(0)).sum()/6/np.log(2)
    results.append(dict(K=k,common=use.sum(),union=union.sum(),multiway_Jaccard=use.sum()/union.sum(),
                        MI_bits=mi,JS_bits_shared_equal_prior=js))
    print(results[-1],flush=True)
write('engineering_overlap.csv',results)

pred=np.full(y.shape,-1)
rows=[]
for train,test in LeaveOneGroupOut().split(x,y,maps):
    assert not set(maps[train]) & set(maps[test])
    assert np.unique(np.bincount(y[test])).size==1
    model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,n_jobs=5,random_state=123)
    model.fit(x[train],y[train])
    pred[test]=model.predict(x[test])
    rows.append(dict(test_map=int(maps[test[0]]),frames=len(test),accuracy=accuracy_score(y[test],pred[test])))
    print(rows[-1],flush=True)
assert np.all(pred>=0)
rows.append(dict(test_map='pooled',frames=len(y),accuracy=accuracy_score(y,pred)))
print(rows[-1])
write('heldout_map_accuracy.csv',rows)
cm=confusion_matrix(y,pred)
assert np.array_equal(cm.sum(1),np.full(6,12000)) and np.isclose(cm.trace()/cm.sum(),rows[-1]['accuracy'])
np.savetxt('heldout_map_confusion.csv',cm,fmt='%d',delimiter=',')
