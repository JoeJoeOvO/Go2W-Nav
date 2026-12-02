import numpy as np
from go2w_nav.terrain_free_loco.evaluation.pca import fit_pca, reconstruction_metrics


def test_balanced_pca_and_full_reconstruction():
    rng=np.random.default_rng(7)
    a=rng.normal(size=(100,16)); b=rng.normal(size=(20,16))+3
    mean,scale,basis,eigen=fit_pca([a,b])
    np.testing.assert_allclose(mean,(a.mean(0)+b.mean(0))/2)
    assert np.all(np.diff(eigen)<=0)
    error=reconstruction_metrics(b,mean,scale,basis,[4,8,16])
    assert error['16']['normalized_mse'] < 1e-25
    assert error['8']['normalized_mse'] <= error['4']['normalized_mse']
    # Repeating one skill must not change its mixture weight.
    m2,s2,v2,e2=fit_pca([np.tile(a,(3,1)),b])
    np.testing.assert_allclose(mean,m2)
    np.testing.assert_allclose(scale,s2)
    np.testing.assert_allclose(eigen,e2)
