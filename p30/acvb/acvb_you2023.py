"""Independent reconstruction of You et al. (2023) ACVB Algorithm 1.

Reference: C. You, J. T. Ormerod, X. Li, C. H. Pang, and X.-H. Zhou,
"An Approximated Collapsed Variational Bayes Approach to Variable
Selection in Linear Regression", JCGS 32(3), 782--792 (2023).
DOI: 10.1080/10618600.2022.2149539

Model (article Equation 5):
 y | beta, gamma, sigma2 ~ N(X diag(gamma) beta, sigma2 I)
 beta | sigma2 ~ N(0, sigma2 * slab_var * I)
 sigma2 ~ Inverse-Gamma(A, B), gamma_j iid Bernoulli(pi).

The variational algorithm below faithfully implements the *update equations*
on article page 786, Algorithm 1. It is NOT the authors' original program.
The article's stopping criterion refers to an approximate lower-bound objective
that is not monotone under their approximations (see their discussion on page
785). We stop on a small maximum change in PIPs and record the value of their
approximate objective for inspection. We do not enforce monotonicity.

No intercept in the stated model. For data with an intercept, the data should
be centered using a consistent convention for ACVB and its Gibbs reference;
this changes the model relative to an explicit unpenalized intercept.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, xlogy


@dataclass
class ACVBResult:
    pips: np.ndarray
    init: str
    converged: bool
    sweeps: int
    max_change: float
    objective_trace: np.ndarray
    max_change_trace: np.ndarray
    slab_var: float
    pi: float
    A: float
    B: float


def _validate_data(X, y, pi, slab_var, A, B):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[1] == 0:
        raise ValueError('X must be n by p with n=len(y) and p>0')
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('X and y must be finite')
    if not (0 < pi < 1) or slab_var <= 0 or A <= 0 or B <= 0:
        raise ValueError('Require pi in (0,1), slab_var>0, A>0, B>0')
    return X, y


def _suff(X, y):
    return X.T @ X, X.T @ y, y @ y


def _quadratic_for_weights(w, gram, xy, tau):
    """y'X W (X'X hadamard Omega + tau*I)^-1 W X'y.

    Here Omega = w w' + diag(w*(1-w)). This is formula on page 785.
    """
    omega = np.outer(w, w)
    np.fill_diagonal(omega, w)
    mat = gram * omega
    mat.flat[::len(w) + 1] += tau
    v = w * xy
    c, lower = cho_factor(mat, lower=True, check_finite=False)
    answer = float(v @ cho_solve((c, lower), v, check_finite=False))
    return answer


def _approx_objective(w, gram, xy, yy, n, pi, slab_var, A, B):
    # Eq. (7) proxy on p. 785, omitting p-dependent O_p(1) terms; this proxy
    # is not necessarily an exact variational lower bound.
    q = _quadratic_for_weights(w, gram, xy, 1.0 / slab_var)
    scale = B + 0.5 * (yy - q)
    if scale <= 0:
        return float('nan')
    k = float(w.sum())
    entropy_plus_prior = float(np.sum(xlogy(w, pi) + xlogy(1-w, 1-pi)
                                      - xlogy(w, w) - xlogy(1-w, 1-w)))
    return (entropy_plus_prior - .5 * k * np.log(n)
            + .5 * (len(w) - k) * np.log(slab_var)
            - (A + n/2) * np.log(scale))


def acvb_fit(X, y, *, pi=0.5, slab_var=1e5, A=1.0, B=1.0,
             init='null', max_sweeps=500, tol=1e-8, damping=1.0,
             order='sequential', seed=0) -> ACVBResult:
    """Fit You et al.'s ACVB using Algorithm 1 (sequential updates).

    init = 'null', 'full', 'half', or a numeric vector with entries in [0,1].
    damping=1 reproduces the published update; damping<1 is an optional
    numerical modification that should be labelled as such if used.
    Initialization is never exactly 0 or 1, to avoid accidental fixed edges.
    """
    X, y = _validate_data(X, y, pi, slab_var, A, B)
    n, p = X.shape
    G, u, yy = _suff(X, y)
    log_prior_penalty = np.log(pi/(1-pi)) - .5*np.log(n) - .5*np.log(slab_var)
    shape = A + n/2
    tau = 1.0/slab_var
    if isinstance(init, str):
        if init == 'null': w = np.full(p, 1e-8)
        elif init == 'full': w = np.full(p, 1-1e-8)
        elif init == 'half': w = np.full(p, .5)
        else: raise ValueError('Unknown initialisation')
        init_label = init
    else:
        w = np.asarray(init, dtype=float).copy()
        if len(w) != p or np.any((w < 0) | (w > 1)):
            raise ValueError('init vector must have length p with entries in [0,1]')
        init_label = 'custom'
    if order not in ('sequential', 'random'):
        raise ValueError('order must be sequential or random')
    if not (0 < damping <= 1):
        raise ValueError('damping must lie in (0,1]')
    rng = np.random.default_rng(seed)
    changes, objectives = [], []
    for sweep in range(1, max_sweeps + 1):
        old = w.copy()
        indices = range(p) if order == 'sequential' else rng.permutation(p)
        for j in indices:
            trial0 = w.copy(); trial0[j] = 0.
            trial1 = w.copy(); trial1[j] = 1.
            q0 = _quadratic_for_weights(trial0, G, u, tau)
            q1 = _quadratic_for_weights(trial1, G, u, tau)
            scale0 = B + .5 * (yy-q0)
            scale1 = B + .5 * (yy-q1)
            if scale0 <= 0 or scale1 <= 0:
                raise FloatingPointError('Invalid positive residual scale')
            # T1 - T0 per Algorithm 1, page 786.
            logodds = -shape * np.log(scale1/scale0) + log_prior_penalty
            w[j] = (1-damping)*w[j] + damping*expit(logodds)
        change = float(np.max(np.abs(w-old)))
        changes.append(change)
        objectives.append(_approx_objective(w, G, u, yy, n, pi, slab_var, A, B))
        if change < tol:
            break
    return ACVBResult(w, init_label, change < tol, sweep, change,
                      np.asarray(objectives), np.asarray(changes),
                      slab_var, pi, A, B)


class CollapsedPosterior:
    """Finite-state collapsed posterior under the *same* model as ACVB."""
    def __init__(self, X, y, *, pi=.5, slab_var=1e5, A=1., B=1., cache_size=100000):
        X, y = _validate_data(X, y, pi, slab_var, A, B)
        self.n, self.p = X.shape
        self.G, self.u, self.yy = _suff(X, y)
        self.pi, self.slab_var, self.A, self.B = pi, slab_var, A, B
        self.tau = 1./slab_var
        self.logit_pi = float(np.log(pi/(1-pi)))
        self.shape = A + self.n/2
        self._cached_logp = lru_cache(maxsize=cache_size)(self._logp_uncached)

    def _logp_uncached(self, mask: int) -> float:
        js = [j for j in range(self.p) if mask & (1<<j)]
        k = len(js)
        if k == 0:
            resid = self.yy
            logdet_cov = 0.
        else:
            m = self.G[np.ix_(js,js)].copy()
            m.flat[::k+1] += self.tau
            c, lower = cho_factor(m, lower=True, check_finite=False)
            u = self.u[js]
            resid = self.yy - float(u @ cho_solve((c,lower), u, check_finite=False))
            logdet_cov = k*np.log(self.slab_var) + 2*np.log(np.diag(c)).sum()
        scale = self.B + .5*resid
        if scale <= 0:
            raise FloatingPointError('Nonpositive collapsed residual scale')
        # constant independent of mask omitted.
        return k*self.logit_pi - .5*logdet_cov - self.shape*np.log(scale)

    def logp(self, mask):
        if mask < 0 or mask >= (1<<self.p):
            raise ValueError('Invalid bit mask')
        return self._cached_logp(int(mask))

    def conditional_inclusion(self, mask, j):
        """Exact collapsed Gibbs conditional Pr(gamma_j=1|gamma_-j,y)."""
        m0 = mask & ~(1<<j)
        logodds = self.logp(m0 | (1<<j)) - self.logp(m0)
        return float(expit(logodds))

    def exact_pips(self, max_p=17):
        """Brute-force exact marginal PIPs, ONLY for small p."""
        if self.p > max_p:
            raise ValueError('Exponential enumeration disabled for p>max_p')
        from scipy.special import logsumexp
        logs = np.array([self.logp(m) for m in range(1<<self.p)])
        probs = np.exp(logs-logsumexp(logs))
        masks = np.arange(1<<self.p)
        return np.array([probs[(masks & (1<<j)) != 0].sum()
                         for j in range(self.p)])

    def gibbs_pips(self, *, sweeps=25000, burn=5000, thin=5,
                   seed=123, init='null'):
        """Single-site collapsed Gibbs; returns PIPs and draws.

        Cached evaluations make this workable for sparse p=30 models; larger
        problems may need a more efficient rank-one updater.
        """
        if burn >= sweeps or thin < 1:
            raise ValueError('Require burn < sweeps and thin>=1')
        rng = np.random.default_rng(seed)
        if init == 'null': mask = 0
        elif init == 'full': mask = (1<<self.p) - 1
        else: raise ValueError('init must be null or full')
        draws = []
        for t in range(sweeps):
            for j in rng.permutation(self.p):
                prob = self.conditional_inclusion(mask, j)
                if rng.random() < prob: mask |= (1<<int(j))
                else: mask &= ~(1<<int(j))
            if t >= burn and (t-burn) % thin == 0:
                draws.append([(mask>>j) & 1 for j in range(self.p)])
        samples = np.asarray(draws, dtype=np.int8)
        return samples.mean(axis=0), samples


def compare_two_initializations(X, y, **kwargs):
    """A diagnostic, not an automatic choice of the better local solution."""
    null = acvb_fit(X, y, init='null', **kwargs)
    full = acvb_fit(X, y, init='full', **kwargs)
    return {'null':null, 'full':full,
            'max_pip_discrepancy':float(np.max(np.abs(null.pips-full.pips)))}
