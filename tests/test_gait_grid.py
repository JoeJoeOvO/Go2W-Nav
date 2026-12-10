import numpy as np
from go2w_nav.terrain_free_loco.datasets.gait_grid import *

def test_grid_roundtrip_sampling_and_transitions():
    assert TOTAL==11750400
    rng=np.random.default_rng(2)
    for _ in range(500):
        cell=int(rng.integers(TOTAL));g,b=decode(cell);assert encode(g,b)==cell
        c=sample(cell,rng);assert locate(g,c)==cell
        for op in OPERATIONS:
            for target in neighbors(cell,c,op):
                v=sample(target,rng,c,op);assert locate(decode(target)[0],v)==target
                if op!='gait':
                    changed=np.where(abs(c-v)>1e-10)[0];assert set(changed).issubset({COMMAND_INDEX[FIELDS.index(op)]})

def test_shared_reservations_and_stage_accounting(tmp_path):
    a=Ledger(tmp_path/'ledger.db',1,'a');b=Ledger(tmp_path/'ledger.db',2,'b')
    first=a.reserve_many([(i,None,None) for i in range(100)])
    second=b.reserve_many([(i,None,None) for i in range(100)])
    assert len(set(x[1] for x in first+second))==200
    a.finish_many([(i,c,150,False) for i,c,_,_ in first])
    following=a.reserve_many([(i,c,cmd) for i,c,cmd,_ in first])
    assert len(set(x[1] for x in following+second))==200
    assert sum(a.snapshot()['gait_frames'].values())==15000
    a.close();b.close()

def test_quality_allows_response_time():
    from go2w_nav.terrain_free_loco.datasets.grid_collection import quality
    c=np.zeros(12);c[0]=1;c[2]=.4
    v=np.zeros((150,3));v[50:,0]=1;w=np.zeros(150);w[50:]=.4
    assert quality(v,w,c,.5,.35)[0]
    assert not quality(v,np.zeros(150),c,.5,.35)[0]


def test_rolling_yaw_limit():
    rng=np.random.default_rng(91)
    assert np.allclose(edges(0)[2],[-.2,-.2/3,.2/3,.2])
    for _ in range(100):
        c=sample(int(rng.integers(SIZES[0])),rng)
        assert abs(c[2])<=.2
        source=encode(1,[6,5,11,2,2,1,4,4]);v=sample(source,rng)
        target=neighbors(source,v,'gait')[0]
        assert decode(target)[0]==0
        assert abs(sample(target,rng,v,'gait')[2])<=.2
