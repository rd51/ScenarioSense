"""Inference as pre-registered: paired percentile bootstrap (10,000 resamples, seed 42), Holm, Kupiec POF.

The bootstrap is PAIRED: one set of resampled event indices per replicate, applied to every system at once, so
system-to-system differences are compared on the same events. `stat(idx)` returns the quantity of interest for a
resample - e.g. macroF1(DL-1) - max over baselines macroF1 for H1 - so any decision rule can be bootstrapped.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sps


@dataclass
class BootstrapResult:
    estimate: float              # the statistic on the full sample
    ci_low: float                # two-sided percentile CI at ci_level
    ci_high: float
    one_sided_lower: float       # lower bound of the one-sided (1 - alpha) CI = alpha percentile
    p_one_sided: float           # bootstrap p for H0: statistic <= 0 (share of replicates <= 0)
    resamples: int
    valid_resamples: int         # replicates where the statistic was defined (e.g. a class missing -> NaN)
    seed: int
    ci_level: float
    alpha: float

    def as_dict(self) -> dict:
        return asdict(self)


def paired_bootstrap(stat: Callable[[np.ndarray], float], n: int, *, resamples: int = 10_000, seed: int = 42,
                     ci_level: float = 0.95, alpha: float = 0.05, strata: Sequence | None = None) -> BootstrapResult:
    """Percentile bootstrap of `stat` over n paired units. With `strata`, resampling is within each stratum (e.g. per
    rolling-origin fold, so every replicate keeps the fold structure)."""
    if n < 2:
        raise ValueError("bootstrap needs n >= 2")
    rng = np.random.default_rng(seed)
    full = float(stat(np.arange(n)))
    if strata is None:
        groups = [np.arange(n)]
    else:
        s = np.asarray(strata)
        groups = [np.flatnonzero(s == g) for g in dict.fromkeys(s.tolist())]
    reps = np.empty(resamples)
    for b in range(resamples):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        reps[b] = stat(idx)
    ok = reps[np.isfinite(reps)]
    if len(ok) < 0.9 * resamples:
        raise ValueError(f"statistic undefined in {resamples - len(ok)} of {resamples} resamples - "
                         "the test set is too small or too unbalanced for this metric")
    lo, hi = np.percentile(ok, [100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2])
    return BootstrapResult(full, float(lo), float(hi), float(np.percentile(ok, 100 * alpha)),
                           float(np.mean(ok <= 0)), resamples, int(len(ok)), seed, ci_level, alpha)


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down. Returns per test: adjusted p and whether H0 is rejected at family-wise alpha."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running, stop = {}, 0.0, False
    for k, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - k) * p))
        running = adj
        stop = stop or p > alpha / (m - k)
        out[name] = {"p": p, "p_holm": adj, "reject": not stop}
    return out


def kupiec_pof(exceedances: int, n: int, p: float = 0.01) -> dict:
    """Kupiec (1995) proportion-of-failures LR test of VaR coverage. H0: exceedance rate = p. chi2(1)."""
    if n <= 0:
        raise ValueError("Kupiec needs n > 0")
    x = exceedances
    phat = x / n

    def ll(rate):
        if rate in (0.0, 1.0):
            return 0.0 if (rate == 0.0 and x == 0) or (rate == 1.0 and x == n) else -np.inf
        return (n - x) * np.log(1 - rate) + x * np.log(rate)

    lr = float(-2 * (ll(p) - ll(phat)))
    return {"exceedances": x, "n": n, "expected": p * n, "rate": phat, "lr": lr,
            "p_value": float(sps.chi2.sf(lr, df=1))}
