import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from acvb_you2023 import (acvb_fit, compare_two_initializations,
                          CollapsedPosterior, _quadratic_for_weights)


def make_data(n=60,p=6,seed=17):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(n,p))
    beta=np.zeros(p); beta[:2]=[1.7,-1.4]
    y=X@beta + rng.normal(size=n)
    return X,y


def test_collapse_matches_direct_n_by_n_marginal():
    X,y=make_data(n=36,p=5)
    pi=.24; s=7.5; A=1.3; B=.7
    target=CollapsedPosterior(X,y,pi=pi,slab_var=s,A=A,B=B)
    n,p=X.shape
    baseline=None
    for mask in range(1<<p):
        js=[j for j in range(p) if mask & (1<<j)]
        C=np.eye(n) + s*X[:,js]@X[:,js].T
        c, lower=cho_factor(C,lower=True)
        resid=y@cho_solve((c,lower),y)
        direct=(len(js)*np.log(pi/(1-pi)) - np.log(np.diag(c)).sum()
                -(A+n/2)*np.log(B+0.5*resid))
        np.testing.assert_allclose(target.logp(mask),direct,atol=1e-9,rtol=1e-11)


def test_conditional_is_ratio_of_exact_enumeration():
    X,y=make_data(n=45,p=5)
    target=CollapsedPosterior(X,y,pi=.13,slab_var=20,A=1.,B=1.)
    logs=np.array([target.logp(i) for i in range(1<<5)])
    for m in [0,3,7,16,28]:
        for j in range(5):
            m0=m & ~(1<<j)
            expected=np.exp(logs[m0 | (1<<j)]-logsumexp([logs[m0],logs[m0|(1<<j)]]))
            np.testing.assert_allclose(target.conditional_inclusion(m,j),expected,atol=1e-12)


def test_gibbs_recovers_exact_small_model():
    X,y=make_data(n=55,p=5)
    target=CollapsedPosterior(X,y,pi=.2,slab_var=8.,A=1.,B=1.)
    exact=target.exact_pips()
    means,samples=target.gibbs_pips(sweeps=22000,burn=2000,thin=2,seed=19)
    assert samples.shape==(10000,5)
    assert np.max(np.abs(means-exact)) < .04, (means,exact)


def test_acvb_pips_and_initializations_are_numerically_valid():
    X,y=make_data(n=120,p=8)
    results=compare_two_initializations(X,y,pi=.2,slab_var=100.,A=1.,B=1.,
                                        tol=1e-8,max_sweeps=250)
    for r in [results['null'],results['full']]:
        assert r.converged, (r.init,r.max_change)
        assert np.all(np.isfinite(r.pips))
        assert np.all((r.pips>=0) & (r.pips<=1))
        assert np.all(np.isfinite(r.objective_trace))
    assert results['null'].pips[0]>.8 and results['null'].pips[1]>.8


def test_acvb_pips_have_correct_order_for_strong_signals():
    X,y=make_data(n=160,p=10,seed=100)
    res=acvb_fit(X,y,pi=.2,slab_var=25.,A=1.,B=1.,max_sweeps=300)
    assert res.converged
    assert min(res.pips[:2]) > max(res.pips[2:])


def test_weighted_moment_matrix_formula():
    rng=np.random.default_rng(55)
    X=rng.normal(size=(25,4)); y=rng.normal(size=25)
    G=X.T@X; u=X.T@y; w=np.array([0.2,0.5,0.9,0.1]); tau=.3
    moment=np.outer(w,w)+np.diag(w*(1-w))
    M=G*moment+tau*np.eye(4)
    expected=(w*u)@np.linalg.solve(M,w*u)
    np.testing.assert_allclose(_quadratic_for_weights(w,G,u,tau),expected)


def test_high_dim_p30_smoke():
    X,y=make_data(n=90,p=30,seed=3)
    # The example has only two active effects; positive finite diagnostics
    # and a deterministic result are the basic high-dimensional smoke test.
    a=acvb_fit(X,y,pi=.1,slab_var=50.,A=1.,B=1.,tol=1e-7,max_sweeps=250)
    b=acvb_fit(X,y,pi=.1,slab_var=50.,A=1.,B=1.,tol=1e-7,max_sweeps=250)
    assert a.converged
    np.testing.assert_allclose(a.pips,b.pips,rtol=0,atol=1e-12)
