# Experiment 3: independent ACVB implementation (You et al., 2023)

This directory contains the **independent research implementation** used for
Experiment 3 of *Bayesian variable selection via collapsed importance-weighted
variational inference over discrete model spaces*.

It reconstructs the approximate collapsed variational Bayes (ACVB) procedure
from **You et al. (2023)**, *An Approximated Collapsed Variational Bayes Approach
to Variable Selection in Linear Regression*, JCGS 32(3), 782–792.
**This is not code supplied by the authors of that paper.**

For the Carbonetto--Stephens (2012) comparison, see the separate, existing
`../varbvs/run_varbvs_mcmc_benchmark_p30.R` in Mai's repository. That script
uses the actual R package `varbvs`, not a substitute reconstruction.

## Inputs and model comparison

The scripts reuse Mai's 50 simulated p=30 datasets in `../data_new/`; there is
**no duplicated dataset** in this folder. The data are centered for the
no-intercept ACVB model, and the ACVB approximation and collapsed Gibbs
reference share exactly the same prior and likelihood. The model formulations
for ACVB, varbvs, and our own method differ; each variational method is
compared **against its corresponding posterior reference**, not against one
common posterior. No importance-sampling post-processing is applied.

The ACVB model uses inclusion prior pi=0.5, slab variance 1e5 and inverse-gamma
hyperparameters A=B=1; the latter are comparison-specific choices held fixed
in both ACVB and its Gibbs reference. The ACVB algorithm uses the published
undamped updates and three initialisations (null, full, half). The highest
value of the published **approximate** objective selects the reported fit.
This objective is a selection proxy, **not a verified exact ELBO**.

## Run from repository root

Requirements: Python 3.10+, NumPy, SciPy, pandas and pytest (for tests).

```bash
python -m pip install -r p30/acvb/requirements.txt
python -m pytest -q p30/acvb/test_acvb.py p30/acvb/test_blocked_gibbs.py p30/acvb/test_acvb_multistart.py
python p30/acvb/run_experiment3_acvb.py \
  --data-dir p30/data_new \
  --output-dir p30/acvb/output_acvb \
  --workers 4
```

The full reference Gibbs calculation on all 50 datasets is computationally
expensive. To run a single replicate first, add `--replicates 0 --workers 1`.
Results are generated under `output_acvb/`, which is ignored by Git. The
repo's original `p30/varbvs/` results remain unchanged.

## Key files

- `acvb_you2023.py`: ACVB updates and model-matched collapsed posterior.
- `acvb_multistart.py`: selection among the three initialisations using the
  published approximate objective.
- `blocked_gibbs.py`: additional blocked Gibbs transition for mixing.
- `run_experiment3_acvb.py`: 50-replicate ACVB and matched Gibbs comparison.
- `test_*.py`: basic mathematical and implementation checks.
- `validate_initialisation_objectives.py`: optional Monte Carlo check of
  objective-based initialisation ranking; use its help/documentation before
  running, since it is intended for selected diagnostic datasets.

The simulation datasets, intermediate results, plot-generation scripts and
large cached Gibbs draws are **not** duplicated in this contribution.
