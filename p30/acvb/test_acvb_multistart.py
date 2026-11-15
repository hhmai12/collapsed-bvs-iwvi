"""Tests for objective-based, Gibbs-blind ACVB initialisation selection."""
import numpy as np
from acvb_multistart import fit_acvb_multistart, STARTS, TIE_TOL


def test_multistart_is_finite_converged_and_selects_highest_objective():
    rng=np.random.default_rng(187)
    X=rng.normal(size=(100,8))
    y=0.5*X[:,0]-0.8*X[:,3]+rng.normal(scale=2,size=100)
    selected, fits, scores=fit_acvb_multistart(X,y,pi=0.1,slab_var=100,A=1,B=1,
                              max_sweeps=200,tol=1e-8)
    assert tuple(fits)==STARTS
    assert all(fits[s].converged for s in STARTS)
    assert all(np.isfinite(scores[s]) for s in STARTS)
    assert max(scores.values())-scores[selected.init] <= TIE_TOL
    np.testing.assert_array_equal(selected.pips,fits[selected.init].pips)
