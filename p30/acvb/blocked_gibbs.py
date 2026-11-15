"""Exact collapsed Gibbs with supplementary overlapping adjacent-pair updates.

A complete single-site random-scan Gibbs sweep is followed by a uniform
random adjacent pair blocked Gibbs update. Each pair is sampled from its
four exact conditional probabilities. The kernel retains the exact collapsed
posterior as stationary distribution and can help switch between correlated
predictors that single-site updates mix across slowly.
"""
import numpy as np


def adjacent_pair_gibbs(posterior, *, sweeps=24000, burn=4000, thin=2,
                        seed=0, init='null'):
    if burn >= sweeps: raise ValueError('burn must be < sweeps')
    rng=np.random.default_rng(seed)
    p=posterior.p
    mask=0 if init=='null' else (1<<p)-1
    draws=[]
    for t in range(sweeps):
        for j in rng.permutation(p):
            j=int(j)
            prob=posterior.conditional_inclusion(mask,j)
            if rng.random()<prob: mask |= (1<<j)
            else: mask &= ~(1<<j)
        # Random neighboring pair, four exact conditional states.
        j=int(rng.integers(p-1))
        pair=(1<<j)|(1<<(j+1))
        base=mask & ~pair
        states=(base,base|(1<<j),base|(1<<(j+1)),base|pair)
        lw=[posterior.logp(s) for s in states]
        z=max(lw)
        weights=np.exp(np.array(lw)-z)
        threshold=rng.random()*float(weights.sum())
        mask=states[min(int(np.searchsorted(np.cumsum(weights), threshold)),3)]
        if t>=burn and (t-burn)%thin==0:
            draws.append([(mask>>j)&1 for j in range(p)])
    draws=np.asarray(draws,dtype=np.int8)
    return draws.mean(axis=0),draws
