"""H2 tail baselines (peaks over threshold).

    G(e; xi, sigma) = 1 - (1 + xi e / sigma)^(-1/xi),  e = y - u > 0,  u = 90th percentile of the training fold
    q_tau = u + sigma/xi * (((1 - tau) / zeta_u)^(-xi) - 1),  zeta_u = P(Y > u)     (xi -> 0: exponential limit)

UnconditionalGPD   classical LDA severity tail (one xi, one sigma)
GamGPD             xi constant, log sigma(x) = b0 + spline/one-hot(x) . b  (ridge-penalised MLE)

Amounts are USD CPI-adjusted to the base month (prereg H2: Dec-2025 USD via FRED CPIAUCSL) with `cpi_adjust`.
UAE events never train a severity tail (CLAUDE.md §7, L3): fit() refuses them when regulators are passed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config_sha256, load_config

from ..data.schema import UAE_REGULATORS as UAE  # noqa: E402  (single source)
_XI_EPS = 1e-6


class InsufficientTailData(ValueError):
    """Fewer exceedances than the protocol's minimum: the fold is reported, not fitted."""


def cpi_adjust(amount_usd: Sequence[float], dates: Sequence, cpi: pd.DataFrame, base: str = "2025-12") -> np.ndarray:
    """Nominal USD -> base-month USD. cpi: columns date, value (monthly CPIAUCSL). Uses the action month's CPI."""
    c = cpi.assign(month=pd.to_datetime(cpi["date"]).dt.to_period("M")).groupby("month")["value"].last()
    base_v = c.get(pd.Period(base, "M"))
    if base_v is None or np.isnan(base_v):
        raise ValueError(f"CPI has no value for the base month {base}")
    m = pd.to_datetime(pd.Series(dates)).dt.to_period("M")
    v = m.map(c).to_numpy(float)
    if np.isnan(v).any():
        raise ValueError(f"CPI missing for {int(np.isnan(v).sum())} action month(s)")
    return np.asarray(amount_usd, float) * base_v / v


def _refuse_uae(regulators):
    if regulators is not None and set(regulators) & UAE:
        raise ValueError("UAE events never train a severity tail (L3)")


def _gpd_nll(xi: float, log_sigma: np.ndarray, e: np.ndarray) -> float:
    sigma = np.exp(log_sigma)
    z = e / sigma
    if abs(xi) < _XI_EPS:
        return float(np.sum(log_sigma + z))
    t = 1 + xi * z
    if np.any(t <= 0):
        return np.inf
    return float(np.sum(log_sigma + (1 + 1 / xi) * np.log(t)))


def _quantile(u: float, xi: float, sigma, zeta: float, tau: float):
    r = (1 - tau) / zeta
    if r >= 1:
        raise ValueError(f"tau={tau} is below the threshold's quantile level; use the empirical body")
    if abs(xi) < _XI_EPS:
        return u + sigma * (-np.log(r))
    return u + sigma / xi * (r ** (-xi) - 1)


@dataclass
class UnconditionalGPD:
    threshold_quantile: float | None = None
    u: float = float("nan")
    xi: float = float("nan")
    sigma: float = float("nan")
    zeta: float = float("nan")
    n_exceed: int = 0
    config_sha256: str = ""

    def fit(self, y: Sequence[float], regulators: Sequence[str] | None = None) -> "UnconditionalGPD":
        _refuse_uae(regulators)
        cfg = load_config()["H2"]
        q = self.threshold_quantile or cfg["threshold_quantile"]
        y = np.asarray(y, float)
        self.u = float(np.quantile(y, q))
        e = y[y > self.u] - self.u
        self.n_exceed = int(len(e))
        if self.n_exceed < cfg["min_exceedances"]:
            raise InsufficientTailData(f"{self.n_exceed} exceedances < {cfg['min_exceedances']}")
        self.zeta = self.n_exceed / len(y)
        start = np.array([0.1, np.log(e.mean())])
        res = minimize(lambda p: _gpd_nll(p[0], np.full(len(e), p[1]), e), start, method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
        self.xi, self.sigma = float(res.x[0]), float(np.exp(res.x[1]))
        self.config_sha256 = config_sha256()
        return self

    def quantile(self, tau: float, n: int = 1) -> np.ndarray:
        return np.full(n, _quantile(self.u, self.xi, self.sigma, self.zeta, tau))


@dataclass
class GamGPD:
    """xi constant; log sigma = b0 + B(x) b with cubic B-splines for numeric and one-hot for categorical covariates."""
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    threshold_quantile: float | None = None
    u: float = float("nan")
    xi: float = float("nan")
    zeta: float = float("nan")
    n_exceed: int = 0
    config_sha256: str = ""

    def _design(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        from sklearn.preprocessing import OneHotEncoder, SplineTransformer

        parts = []
        if self.numeric:
            if fit:
                s = load_config()["H2"]["gam"]["numeric_spline"]
                self._spl = SplineTransformer(n_knots=s["n_knots"], degree=s["degree"], knots="quantile",
                                              extrapolation="constant", include_bias=False).fit(X[self.numeric])
            parts.append(self._spl.transform(X[self.numeric]))
        if self.categorical:
            if fit:
                self._ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False).fit(
                    X[self.categorical].astype(str))
            parts.append(self._ohe.transform(X[self.categorical].astype(str)))
        return np.hstack(parts) if parts else np.zeros((len(X), 0))

    def fit(self, y: Sequence[float], X: pd.DataFrame, regulators: Sequence[str] | None = None) -> "GamGPD":
        _refuse_uae(regulators)
        cfg = load_config()["H2"]
        q = self.threshold_quantile or cfg["threshold_quantile"]
        y = np.asarray(y, float)
        X = X.reset_index(drop=True)
        self.u = float(np.quantile(y, q))
        m = y > self.u
        e = y[m] - self.u
        self.n_exceed = int(m.sum())
        if self.n_exceed < cfg["min_exceedances"]:
            raise InsufficientTailData(f"{self.n_exceed} exceedances < {cfg['min_exceedances']}")
        self.zeta = self.n_exceed / len(y)
        B = self._design(X.loc[m].reset_index(drop=True), fit=True)
        lam = cfg["gam"]["ridge_lambda"]
        k = B.shape[1]

        def obj(p):
            xi, b0, b = p[0], p[1], p[2:]
            return _gpd_nll(xi, b0 + B @ b, e) + lam * float(b @ b)

        start = np.concatenate([[0.1, np.log(e.mean())], np.zeros(k)])
        res = minimize(obj, start, method="L-BFGS-B" if k else "Nelder-Mead",
                       bounds=[(-0.49, 2.0)] + [(None, None)] * (k + 1) if k else None)
        self.xi, self._b0, self._b = float(res.x[0]), float(res.x[1]), res.x[2:]
        self.converged = bool(res.success)
        self.config_sha256 = config_sha256()
        return self

    def sigma(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self._b0 + self._design(X.reset_index(drop=True), fit=False) @ self._b)

    def quantile(self, tau: float, X: pd.DataFrame) -> np.ndarray:
        return _quantile(self.u, self.xi, self.sigma(X), self.zeta, tau)
