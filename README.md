# final-code
# Bayesian Variable Selection

This repository presents the simulation code for **p = 30**, comparing five variational methods with a collapsed Gibbs reference.

The same methods and workflow apply to other predictor dimensions after updating the input data and dimension-specific settings, including the current p = 30 checks.

## Notebooks

The four VIMCO methods optimise the importance-weighted variational Rényi bound.

| Notebook | Description |
| --- | --- |
| `p30_ELBO_training_tau2_1_final.ipynb` | Ordinary ELBO baseline with a score-function gradient and lagged control variates. |
| `p30_VIMCO_star_training_tau2_1_final.ipynb` | VIMCO* with a per-variable control-variate baseline and fixed alpha. |
| `p30_VIMCO_star_annealed_training_tau2_1_final.ipynb` | VIMCO* with ESS-based alpha annealing. |
| `p30_VIMCO_GM_training_tau2_1_final.ipynb` | VIMCO-GM with a geometric-mean leave-one-out baseline and fixed alpha. |
| `p30_VIMCO_GM_annealed_training_tau2_1_final.ipynb` | VIMCO-GM with ESS-based alpha annealing. |
| `p30_Gibbs_training_tau2_1_final.ipynb` | Four collapsed Gibbs chains providing reference PIPs, inclusion draws and scalar traces. |
| `p30_postprocess_fullgrid_first_final.ipynb` | Evaluated-ELBO configuration selection; Original VI, Original PSIS, iterative Damped PSIS and IWMM PSIS comparisons; Gibbs diagnostics, metrics, sensitivity tables, F-tests and figures. |

## Inputs and outputs

Training reads the CSV files in `data_new`. The VI notebooks save PIPs, inclusion logits, runtime, iteration counts and configuration metadata. Post-processing reads these outputs and the saved Gibbs chains. The full S–N sensitivity analysis, including F-tests comparing mean performance across allocations, is included only for **p = 30** to support the choice of **S = 1, N = 300**. This allocation is used for the main VIMCO results and fixed in the higher-dimensional experiments.
