import numpy as np
from acvb_you2023 import CollapsedPosterior
from blocked_gibbs import adjacent_pair_gibbs

def test_adjacent_pair_gibbs_recovers_small_exact_posterior():
    rng=np.random.default_rng(643)
    X=rng.normal(size=(65,5))
    y=1.2*X[:,0]-.7*X[:,1]+rng.normal(size=65)
    target=CollapsedPosterior(X,y,pi=.2,slab_var=9,A=1.,B=1.)
    exact=target.exact_pips()
    pip,draws=adjacent_pair_gibbs(target,sweeps=12000,burn=2000,thin=1,seed=654)
    assert draws.shape==(10000,5)
    np.testing.assert_allclose(pip,exact,atol=.035,rtol=0)
