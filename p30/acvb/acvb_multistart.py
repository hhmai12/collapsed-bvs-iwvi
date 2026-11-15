"""Pre-specified multistart selection for the independently reconstructed ACVB.

We compare the paper's *approximate collapsed objective* from page 785,
not the exact collapsed ELBO. It omits O_p(1) remainder terms and is not
known to increase monotonically under ACVB's approximate coordinate updates.
We select only between converged solutions, without consulting Gibbs PIPs.
"""

from __future__ import annotations
from acvb_you2023 import acvb_fit
import numpy as np

STARTS = ('null', 'full', 'half')
TIE_TOL = 1e-7


def fit_acvb_multistart(X, y, *, starts=STARTS, tie_tol=TIE_TOL, **kwargs):
    """Return selected ACVB fit, all start results and objective values.

    Highest approximate objective wins. Start order breaks numerical ties;
    default priority is null, full, half. All fits must converge and have
    finite objective values. Neither Gibbs reference nor true beta is used.
    """
    results = {name: acvb_fit(X, y, init=name, **kwargs) for name in starts}
    scores = {name: float(result.objective_trace[-1])
              for name, result in results.items()}
    for name in starts:
        if not results[name].converged:
            raise RuntimeError(f'ACVB start {name} failed to converge')
        if not np.isfinite(scores[name]):
            raise FloatingPointError(f'ACVB start {name} has nonfinite objective')
    best_score = max(scores.values())
    selected = next(name for name in starts if best_score - scores[name] <= tie_tol)
    return results[selected], results, scores
