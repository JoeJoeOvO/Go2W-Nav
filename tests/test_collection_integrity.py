import numpy as np
from go2w_nav.terrain_free_loco.datasets.collection_integrity import pair_quotas,continuous_steps,recording_latch


def test_pair_quotas_partition_and_balance():
    for cells in (27,36):
        a=pair_quotas(4200000,cells,0,2);b=pair_quotas(4200000,cells,1,2)
        assert (a+b).sum()==4200000
        assert not ((a>0)&(b>0)).any()
        assert (a+b).max()-(a+b).min()<=1


def test_latched_recording_survives_window_exit_and_resets():
    state=np.zeros(2,bool)
    assert recording_latch(state,np.array([True,False])).tolist()==[True,False]
    assert recording_latch(state,np.array([False,False])).tolist()==[True,False]
    assert recording_latch(state,np.array([False,True])).tolist()==[True,True]
    recording_latch(state,np.zeros(2,bool),reset=[0])
    assert state.tolist()==[False,True]
    assert continuous_steps([267,268,269,270])
    assert not continuous_steps([267,274])
    assert not continuous_steps([1,1])
    assert not continuous_steps([])
