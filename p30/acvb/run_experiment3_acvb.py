"""Reproduce p=30 ACVB-vs-own-Gibbs PIP scatter data for the 50 fixed simulation replicates.

Research reconstruction of You et al. (2023), Algorithm 1; not the authors' package.

The original simulated data include an intercept. We center both X and y, then
fit You et al.'s no-intercept model to these centered data. The ACVB algorithm
and collapsed Gibbs sampler use *exactly the same* likelihood/prior.

Prior choice: pi=.5, slab_var=1e5 as in article examples, with IG(A=1,B=1)
chosen for this comparison and used consistently by ACVB and collapsed Gibbs.
Original varbvs outputs and its separate Gibbs target are left untouched.
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from acvb_you2023 import CollapsedPosterior
from acvb_multistart import fit_acvb_multistart, STARTS, TIE_TOL
from blocked_gibbs import adjacent_pair_gibbs


PRIOR={'pi':0.5,'slab_var':1e5,'A':1.0,'B':1.0}
NCHAINS=4
SWEEPS=int(os.environ.get("ACVB_GIBBS_SWEEPS", "22000"))
BURN=int(os.environ.get("ACVB_GIBBS_BURN", "4000"))
THIN=int(os.environ.get("ACVB_GIBBS_THIN", "2"))
KERNEL=os.environ.get("ACVB_GIBBS_KERNEL", "single_site")


def validate_data(data_dir):
    truth=pd.read_csv(data_dir/'fixed_beta_and_active_set.csv')
    truth=truth[truth.variable_name.ne('Intercept')].copy()
    truth=truth.set_index('variable_name').reindex([f'X{i}' for i in range(1,31)])
    if truth['beta'].isna().any() or truth.shape[0] != 30:
        raise RuntimeError('Incomplete active-set truth')
    if sum(int(x) for x in truth.is_true_active) != 5:
        raise RuntimeError('Unexpected number of true active predictors')
    for r in range(50):
        p = data_dir/f'seed_{r:02d}.csv'
        if not p.exists(): raise FileNotFoundError(p)
    return truth


def load_dataset(data_dir,replicate):
    d=pd.read_csv(data_dir/f'seed_{replicate:02d}.csv')
    assert d.shape[0]==1000
    xcols=[f'X{i}' for i in range(1,31)]
    X=d[xcols].to_numpy(dtype=float).copy()
    y=d.y.to_numpy(dtype=float).copy()
    # Same centering is applied to the variational fit and Gibbs posterior.
    X-=X.mean(axis=0)
    y-=y.mean()
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise RuntimeError('Nonfinite data')
    return X,y


def simple_split_rhat(samples):
    """Classical split Rhat for binary PIPs; nan when all chains are constant.
    Unreliable in rare-event tails; report chain spread alongside it.
    """
    ns, p = samples[0].shape
    half=ns//2
    a=np.vstack([s[:half].mean(axis=0)[None,:] for s in samples]
                + [s[half:2*half].mean(axis=0)[None,:] for s in samples])
    s2=np.vstack([s[:half].var(axis=0,ddof=1)[None,:] for s in samples]
                 + [s[half:2*half].var(axis=0,ddof=1)[None,:] for s in samples])
    within=s2.mean(axis=0)
    between=half*a.var(axis=0,ddof=1)
    varhat=(half-1)/half*within+between/half
    with np.errstate(invalid='ignore',divide='ignore'):
        out=np.sqrt(varhat/within)
    out=np.where((within==0)&(between==0),1.0,out)
    return out


def run_one(r,data_dir,output_dir):
    out=output_dir/f'replicate_{r:02d}_acvb_vs_gibbs_pips.csv'
    diagfile=output_dir/f'replicate_{r:02d}_diagnostics.json'
    if out.exists() and diagfile.exists():
        return (r,'cached',json.loads(diagfile.read_text()))
    start=time.perf_counter()
    X,y=load_dataset(data_dir,r)
    selected, starts, scores = fit_acvb_multistart(
        X, y, tol=1e-8, max_sweeps=300, **PRIOR)
    res0, res1, reshalf = starts['null'], starts['full'], starts['half']
    posterior=CollapsedPosterior(X,y,cache_size=200000,**PRIOR)
    chains=[]
    for ch in range(NCHAINS):
        init='null' if ch%2 ==0 else 'full'
        kernel=adjacent_pair_gibbs if KERNEL=='adjacent_pair' else posterior.gibbs_pips
        if KERNEL not in ('single_site','adjacent_pair'): raise ValueError(KERNEL)
        if KERNEL=='adjacent_pair':
            _,sample=kernel(posterior,sweeps=SWEEPS,burn=BURN,thin=THIN,
                                      seed=20261106+1009*r+ch,init=init)
        else:
            _,sample=kernel(sweeps=SWEEPS,burn=BURN,thin=THIN,
                                      seed=20261106+1009*r+ch,init=init)
        chains.append(sample)
    arr=np.stack(chains,axis=0)
    # Posterior means obtained by pooling independent chains (equal lengths).
    means=arr.mean(axis=(0,1))
    chain_pips=arr.mean(axis=1)
    splitr=simple_split_rhat(list(arr))
    splitdiff=(abs(arr[:,:arr.shape[1]//2,:].mean(axis=(0,1))-
                   arr[:,arr.shape[1]//2:,:].mean(axis=(0,1))))
    rec={'replicate':r,
         'acvb_converged_null':res0.converged,
         'acvb_converged_full':res1.converged,
         'acvb_null_sweeps':res0.sweeps,
         'acvb_full_sweeps':res1.sweeps,
         'acvb_half_sweeps':reshalf.sweeps,
         'acvb_converged_half':reshalf.converged,
         'acvb_selected_start':selected.init + '_init',
         'acvb_selected_approx_objective':scores[selected.init],
         'acvb_approx_objectives_by_start':scores,
         'acvb_starts':list(STARTS),
         'acvb_start_selection_rule':f'highest approximate objective; numerical ties within {TIE_TOL} use {STARTS} order',
         'max_acvb_init_pip_difference':float(max(
             np.max(np.abs(starts[a].pips-starts[b].pips))
             for j,a in enumerate(STARTS) for b in STARTS[j+1:])),
         'max_gibbs_chain_pip_range':float(np.ptp(chain_pips,axis=0).max()),
         'max_gibbs_split_half_pip_difference':float(splitdiff.max()),
         'max_gibbs_split_rhat':float(np.nanmax(splitr)),
         'num_gibbs_split_rhat_nonfinite':int(np.sum(~np.isfinite(splitr))),
         'gibbs_chains':NCHAINS,
         'gibbs_kernel':KERNEL,
         'gibbs_total_sweeps':SWEEPS,
         'gibbs_burn_sweeps':BURN,
         'gibbs_thin':THIN,
         'gibbs_retained_per_chain':int(arr.shape[1]),
         'elapsed_seconds':time.perf_counter()-start,
         'posterior_cached_states':posterior._cached_logp.cache_info().currsize,
         'acvb_model':'centered-data/no-intercept Bernoulli-Gaussian',
         'prior':PRIOR}
    true=pd.read_csv(data_dir/'fixed_beta_and_active_set.csv')
    true=true.set_index('variable_name')
    rows=[]
    for i in range(30):
        nm=f'X{i+1}'
        rows.append({'replicate_id':r,'variable':nm,
                     'true_active':int(true.loc[nm,'is_true_active']),
                     'true_beta':float(true.loc[nm,'beta']),
                     'method':'ACVB',
                     'procedure':'Original VI',
                     'estimated_pip':float(selected.pips[i]),
                     'acvb_selected_start':selected.init + '_init',
                     'acvb_selected_approx_objective':scores[selected.init],
                     'acvb_null_init_pip':float(res0.pips[i]),
                     'acvb_half_init_pip':float(reshalf.pips[i]),
                     'gibbs_pip':float(means[i]),
                     'acvb_full_init_pip':float(res1.pips[i]),
                     'gibbs_chain_min_pip':float(chain_pips[:,i].min()),
                     'gibbs_chain_max_pip':float(chain_pips[:,i].max()),
                     'gibbs_split_rhat':float(splitr[i])})
    pd.DataFrame(rows).to_csv(out,index=False)
    diagfile.write_text(json.dumps(rec,indent=2))
    return (r,'completed',rec)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,default=ROOT/'datasets')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'output_acvb')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--replicates',type=int,nargs='*',default=list(range(50)))
    args=ap.parse_args()
    validate_data(args.data_dir)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs={pool.submit(run_one,r,args.data_dir,args.output_dir):r for r in args.replicates}
        for fut in as_completed(futs):
            try:
                r,sts,rec=fut.result()
                print(f'{r:02d} {sts} time={rec["elapsed_seconds"]:.1f}s initdiff={rec["max_acvb_init_pip_difference"]:.4g} Rhat={rec["max_gibbs_split_rhat"]:.3f} maxChainRange={rec["max_gibbs_chain_pip_range"]:.3f}',flush=True)
            except BaseException as e:
                print('FAILED',futs[fut],repr(e),flush=True)
                raise
    frames=[];diags=[]
    for r in range(50):
        path=args.output_dir/f'replicate_{r:02d}_acvb_vs_gibbs_pips.csv'
        if not path.exists(): continue
        frames.append(pd.read_csv(path))
        diags.append(json.loads((args.output_dir/f'replicate_{r:02d}_diagnostics.json').read_text()))
    if frames:
        df=pd.concat(frames,ignore_index=True)
        assert df.groupby('replicate_id').size().eq(30).all()
        df.to_csv(args.output_dir/'acvb_vs_gibbs_pips_by_variable.csv',index=False)
        df[['replicate_id','variable','true_active','method','procedure','estimated_pip','gibbs_pip']].to_csv(
            args.output_dir/'p30_acvb_vs_gibbs_pips_plotting.csv',index=False)
    if diags:
        init_rows=[]
        for d in diags:
            obj=d['acvb_approx_objectives_by_start']
            init_rows.append({'replicate':d['replicate'],
                'selected_start':d['acvb_selected_start'],
                **{f'objective_{s}':obj[s] for s in STARTS},
                'max_pip_difference_across_starts':d['max_acvb_init_pip_difference']})
        pd.DataFrame(init_rows).to_csv(args.output_dir/'acvb_initialization_selection.csv',index=False)
        diagflat=[]
        for d in diags:
            d=dict(d); d.pop('prior');diagflat.append(d)
        pd.DataFrame(diagflat).to_csv(args.output_dir/'acvb_diagnostics_by_replicate.csv',index=False)
        (args.output_dir/'run_metadata.json').write_text(json.dumps({
            'n_replicates_completed':len(diags),
            'prior':PRIOR,'num_chains':NCHAINS,'gibbs_sweep_plan':'adaptive per-replicate, see acvb_diagnostics_by_replicate.csv',
            'default_gibbs_total_sweeps':22000,
            'default_gibbs_burn_sweeps':4000,'default_gibbs_thin':2,
            'acvb_init_for_plot':'highest approximate objective over null, full, half initialisations',
            'selection_rule':{'starts':list(STARTS),
                'criterion':'maximum approximate collapsed objective; not the exact ELBO',
                'tie_tolerance':TIE_TOL,'uses_gibbs_reference':False},
            'notes':['The method and Gibbs use an identical collapsed posterior for centered data.',
                     'Independent reconstruction of You et al. Algorithm 1.',
                     'No attempt to match different methods posterior priors.',
                     'ACVB objective differences across starts are reported.',
                     'MCMC diagnostics are basic split-Rhat and chain range; not guarantees.']
        },indent=2))

if __name__=='__main__':
    main()
