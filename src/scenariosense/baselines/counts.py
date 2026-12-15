"""H3 count baselines: homogeneous and non-homogeneous (log-linear in monthly z(t)) Poisson processes.

Time is in days. A point process on [a, b) has log-likelihood  sum_i log lambda(t_i) - integral_a^b lambda(t) dt.
For the paired bootstrap in eval.harness.decide_h3 the held-out log-likelihood is split into per-event terms:
log lambda(t_i) - Lambda / N (each event carries an equal share of the compensator), so the per-event terms sum to
the total and the per-event delta between two models is well defined on the same events.

Ties (prereg H3): PRIMARY - same-day events of one regulator collapse into one batch event with mark = count;
SENSITIVITY - uniform jitter within the day (seed 42).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config_sha256, load_config


def collapse_batches(dates: pd.Series, regulator: pd.Series | None = None) -> pd.DataFrame:
    """One row per (regulator, day): columns regulator, date, mark (= number of same-day events)."""
    df = pd.DataFrame({"date": pd.to_datetime(dates).dt.normalize(),
                       "regulator": regulator.values if regulator is not None else "all"})
    return df.groupby(["regulator", "date"]).size().rename("mark").reset_index()


def jitter_within_day(dates: pd.Series, seed: int | None = None) -> pd.Series:
    rng = np.random.default_rng(load_config()["seed"] if seed is None else seed)
    d = pd.to_datetime(dates).dt.normalize()
    return d + pd.to_timedelta(rng.uniform(0, 1, len(d)), unit="D")


def _days(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (pd.Timestamp(b) - pd.Timestamp(a)) / pd.Timedelta(days=1)


@dataclass
class HomogeneousPoisson:
    rate: float = float("nan")          # events per day
    config_sha256: str = ""

    def fit(self, times: pd.Series, start, end) -> "HomogeneousPoisson":
        self.rate = len(times) / _days(start, end)
        self.config_sha256 = config_sha256()
        return self

    def compensator(self, start, end, z: pd.DataFrame | None = None) -> float:
        """Expected number of events on [start, end)."""
        return self.rate * max(_days(start, end), 0.0)

    def log_intensity(self, times: pd.Series, z: pd.DataFrame | None = None) -> np.ndarray:
        return np.full(len(times), np.log(self.rate))

    def loglik_terms(self, times: pd.Series, start, end) -> np.ndarray:
        n = len(times)
        comp = self.rate * _days(start, end)
        return np.full(n, np.log(self.rate) - comp / n) if n else np.array([])


@dataclass
class LogLinearPoisson:
    """lambda(t) = exp(b0 + b . z_std(month of t)) per day. z: monthly covariates indexed by pandas Period('M')."""
    b0: float = float("nan")
    config_sha256: str = ""

    @staticmethod
    def _monthly(times: pd.Series, start, end) -> pd.DataFrame:
        months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1), freq="M")
        out = pd.DataFrame(index=months)
        lo = pd.Series(months.start_time, index=months).clip(lower=pd.Timestamp(start))
        hi = pd.Series((months + 1).start_time, index=months).clip(upper=pd.Timestamp(end))
        out["days"] = (hi - lo) / pd.Timedelta(days=1)
        out["count"] = pd.to_datetime(times).dt.to_period("M").value_counts().reindex(months, fill_value=0)
        return out

    def _z(self, z: pd.DataFrame, months) -> np.ndarray:
        zz = z.reindex(months)
        if zz.isna().any().any():
            raise ValueError("covariates missing for some months - use the as-of monthly panel (no look-ahead)")
        return ((zz - self._mu) / self._sd).to_numpy(float)

    def fit(self, times: pd.Series, start, end, z: pd.DataFrame) -> "LogLinearPoisson":
        cfg = load_config()["H3"]["nhpp"]
        m = self._monthly(times, start, end)
        zt = z.reindex(m.index)
        self._cols = list(z.columns)
        self._mu, self._sd = zt.mean(), zt.std(ddof=0).replace(0, 1.0)
        Z = self._z(z, m.index)
        y, off = m["count"].to_numpy(float), np.log(m["days"].to_numpy(float))
        lam = cfg["ridge_lambda"]

        def nll(p):
            eta = p[0] + Z @ p[1:] + off
            return float(np.sum(np.exp(eta) - y * eta)) + lam * float(p[1:] @ p[1:])

        def grad(p):
            r = np.exp(p[0] + Z @ p[1:] + off) - y
            return np.concatenate([[r.sum()], Z.T @ r + 2 * lam * p[1:]])

        p0 = np.concatenate([[np.log(max(y.sum(), 0.5) / m["days"].sum())], np.zeros(Z.shape[1])])
        res = minimize(nll, p0, jac=grad, method="L-BFGS-B")
        self.b0, self.b = float(res.x[0]), res.x[1:]
        self.converged = bool(res.success)
        self.config_sha256 = config_sha256()
        return self

    def intensity(self, times: pd.Series, z: pd.DataFrame) -> np.ndarray:
        months = pd.to_datetime(times).dt.to_period("M")
        return np.exp(self.b0 + self._z(z[self._cols], months) @ self.b)

    def compensator(self, start, end, z: pd.DataFrame) -> float:
        """Expected number of events on [start, end): sum over months of lambda(month) * days in the window."""
        if pd.Timestamp(end) <= pd.Timestamp(start):
            return 0.0
        m = self._monthly(pd.Series([], dtype="datetime64[ns]"), start, end)
        return float(np.sum(np.exp(self.b0 + self._z(z[self._cols], m.index) @ self.b) * m["days"]))

    def log_intensity(self, times: pd.Series, z: pd.DataFrame) -> np.ndarray:
        return np.log(self.intensity(times, z))

    def loglik_terms(self, times: pd.Series, start, end, z: pd.DataFrame) -> np.ndarray:
        n = len(times)
        if not n:
            return np.array([])
        m = self._monthly(times, start, end)
        comp = float(np.sum(np.exp(self.b0 + self._z(z[self._cols], m.index) @ self.b) * m["days"]))
        return np.log(self.intensity(times, z)) - comp / n
