"""H2 tail baselines (peaks over threshold).

    G(e; xi, sigma) = 1 - (1 + xi e / sigma)^(-1/xi),  e = y - u > 0,  u = 90th percentile of the training fold
    q_tau = u + sigma/xi * (((1 - tau) / zeta_u)^(-xi) - 1),  zeta_u = P(Y > u)     (xi -> 0: exponential limit)

UnconditionalGPD   classical LDA severity tail (one xi, one sigma)
GamGPD             xi constant, log sigma(x) = b0 + spline/one-hot(x) . b  (ridge-penalised MLE)
GbexGPD            sigma(x), xi(x) boosted regression trees (gbex; Velthoen et al. 2023), trees by CV deviance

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


# ============================================================================= gbex (Velthoen et al. 2023)

_GBEX_SMALL = 1e-3


def gpd_point_nll(sigma: np.ndarray, xi: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-observation GPD negative log-likelihood with arrays of sigma and xi. Outside the support (xi < 0 and
    z >= -sigma/xi) the log term is floored, giving a large finite penalty rather than inf."""
    w = z / sigma
    small = np.abs(xi) < _GBEX_SMALL
    xs = np.where(small, _GBEX_SMALL, xi)
    A = np.maximum(1 + xs * w, 1e-10)
    full = np.log(sigma) + (1 + 1 / xs) * np.log(A)
    series = np.log(sigma) + w + xi * (w - w ** 2 / 2)
    return np.where(small, series, full)


def gpd_derivatives(sigma: np.ndarray, xi: np.ndarray, z: np.ndarray):
    """First and second derivatives of the per-observation GPD negative log-likelihood in sigma and in xi
    (closed forms; a second-order series in xi near 0, where the closed form for xi cancels)."""
    w = z / sigma
    small = np.abs(xi) < _GBEX_SMALL
    xs = np.where(small, _GBEX_SMALL, xi)
    A = np.maximum(1 + xs * w, 1e-10)
    den = sigma * (sigma + xi * z)
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    g_s = (sigma - z) / den
    h_s = (den - (sigma - z) * (2 * sigma + xi * z)) / den ** 2
    lA = np.log(A)
    g_x = np.where(small, (w - w ** 2 / 2) + 2 * xi * (-w ** 2 / 2 + w ** 3 / 3),
                   -lA / xs ** 2 + (1 + 1 / xs) * w / A)
    h_x = np.where(small, -w ** 2 + 2 * w ** 3 / 3,
                   2 * lA / xs ** 3 - 2 * w / (xs ** 2 * A) - (1 + 1 / xs) * w ** 2 / A ** 2)
    return g_s, h_s, g_x, h_x


def _gpd_quantile_vec(u: float, xi: np.ndarray, sigma: np.ndarray, zeta: float, tau: float) -> np.ndarray:
    r = (1 - tau) / zeta
    if r >= 1:
        raise ValueError(f"tau={tau} is below the threshold's quantile level; use the empirical body")
    small = np.abs(xi) < _XI_EPS
    safe = np.where(small, 1.0, xi)
    return np.where(small, u + sigma * (-np.log(r)), u + sigma / safe * (r ** (-safe) - 1))


@dataclass
class GbexGPD:
    """Gradient-boosted GPD (gbex; Velthoen, Dombry, Cai & Engelke 2023): sigma(x) and xi(x) are sums of regression
    trees, boosted from the unconditional MLE on the deviance derivatives, with clipped Newton leaf steps and the
    number of trees chosen by cross-validated deviance. Settings and deviations: config/baselines.yaml H2.gbex."""
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    threshold_quantile: float | None = None
    u: float = float("nan")
    zeta: float = float("nan")
    s0: float = float("nan")
    n_exceed: int = 0
    n_trees: int = 0
    report: dict = field(default_factory=dict)
    config_sha256: str = ""

    # --- design
    def _design(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        from sklearn.preprocessing import OneHotEncoder

        parts = []
        if self.numeric:
            parts.append(X[self.numeric].apply(pd.to_numeric, errors="coerce").to_numpy(float))
        if self.categorical:
            if fit:
                self._ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                    X[self.categorical].astype(str))
            parts.append(self._ohe.transform(X[self.categorical].astype(str)))
        return np.hstack(parts) if parts else np.zeros((len(X), 1))

    # --- one boosting run
    def _boost(self, A: np.ndarray, z: np.ndarray, n_trees: int, rng: np.random.Generator,
               A_val: np.ndarray | None = None, z_val: np.ndarray | None = None):
        from sklearn.tree import DecisionTreeRegressor

        g = self._g
        lo, hi = g["xi_bounds"]
        floor = g["sigma_floor"]
        ls, lx = g["lambda_sigma"], g["lambda_sigma"] / g["lambda_ratio"]
        n = len(z)
        sig, xi = np.full(n, self._sigma0), np.full(n, self._xi0)
        if A_val is not None:
            sv, xv = np.full(len(z_val), self._sigma0), np.full(len(z_val), self._xi0)
            curve = [float(gpd_point_nll(sv, xv, z_val).mean())]
        trees, stats = [], {"sigma_clipped": 0, "xi_clipped": 0, "nonpositive_hessian_leaves": 0}
        m = max(2, int(np.floor(g["subsample"] * n)))
        for _ in range(n_trees):
            idx = rng.choice(n, size=m, replace=False)
            g_s, h_s, g_x, h_x = gpd_derivatives(sig[idx], xi[idx], z[idx])
            pair = []
            for grad, hess, par in ((g_s, h_s, "sigma"), (g_x, h_x, "gamma")):
                key = "sigma" if par == "sigma" else "gamma"
                t = DecisionTreeRegressor(max_depth=g["depth"][key], min_samples_leaf=g["min_leaf"][key],
                                          random_state=int(rng.integers(2 ** 31))).fit(A[idx], -grad)
                leaf = t.apply(A[idx])
                val = np.zeros(t.tree_.node_count)
                for lf in np.unique(leaf):
                    s_g, s_h = grad[leaf == lf].sum(), hess[leaf == lf].sum()
                    if s_h > 0:
                        step = -s_g / s_h
                    else:                                     # not covered by the paper's text: gradient step
                        stats["nonpositive_hessian_leaves"] += 1
                        step = -s_g / max((leaf == lf).sum(), 1)
                    val[lf] = np.clip(step, -1.0, 1.0)        # [V] |Newton step| <= 1
                pair.append((t, val))
            trees.append(pair)
            (ts, vs), (tx, vx) = pair
            sig_new = sig + ls * vs[ts.apply(A)]
            xi_new = xi + lx * vx[tx.apply(A)]
            stats["sigma_clipped"] += int((sig_new < floor).sum())
            stats["xi_clipped"] += int(((xi_new < lo) | (xi_new > hi)).sum())
            sig, xi = np.maximum(sig_new, floor), np.clip(xi_new, lo, hi)
            if A_val is not None:
                sv = np.maximum(sv + ls * vs[ts.apply(A_val)], floor)
                xv = np.clip(xv + lx * vx[tx.apply(A_val)], lo, hi)
                curve.append(float(gpd_point_nll(sv, xv, z_val).mean()))
        return trees, stats, (curve if A_val is not None else None)

    # --- fit
    def fit(self, y: Sequence[float], X: pd.DataFrame, regulators: Sequence[str] | None = None) -> "GbexGPD":
        from sklearn.model_selection import KFold

        _refuse_uae(regulators)
        cfg = load_config()
        h2 = cfg["H2"]
        self._g = h2["gbex"]
        q = self.threshold_quantile or h2["threshold_quantile"]
        y = np.asarray(y, float)
        X = X.reset_index(drop=True)
        self.u = float(np.quantile(y, q))
        m = y > self.u
        self.n_exceed = int(m.sum())
        if self.n_exceed < h2["min_exceedances"]:
            raise InsufficientTailData(f"{self.n_exceed} exceedances < {h2['min_exceedances']}")
        self.zeta = self.n_exceed / len(y)
        e = y[m] - self.u
        self.s0 = float(np.median(e))
        z = e / self.s0
        A = self._design(X.loc[m].reset_index(drop=True), fit=True)
        res = minimize(lambda p: _gpd_nll(p[0], np.full(len(z), p[1]), z), [0.1, 0.0], method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})       # [V] start at the MLE
        lo, hi = self._g["xi_bounds"]
        self._xi0, self._sigma0 = float(np.clip(res.x[0], lo, hi)), float(np.exp(res.x[1]))
        seed = cfg["seed"]
        curves = []
        for k, (tr, va) in enumerate(KFold(self._g["cv_folds"], shuffle=True, random_state=seed).split(z)):
            _, _, c = self._boost(A[tr], z[tr], self._g["max_trees"], np.random.default_rng(seed + 1 + k),
                                  A[va], z[va])
            curves.append(c)
        cv = np.mean(curves, axis=0)
        self.n_trees = int(np.argmin(cv))                     # 0 = the unconditional GPD wins
        self._trees, stats, _ = self._boost(A, z, self.n_trees, np.random.default_rng(seed))
        self.report = {"n_trees": self.n_trees, "cv_deviance_at_0": float(cv[0]),
                       "cv_deviance_at_best": float(cv[self.n_trees]),
                       "best_at_max_trees": self.n_trees == self._g["max_trees"], **stats,
                       "unconditional": {"xi": self._xi0, "sigma": self._sigma0 * self.s0}}
        self.config_sha256 = config_sha256()
        return self

    # --- prediction
    def params(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(xi(x), sigma(x)) on the original amount scale."""
        g = self._g
        A = self._design(X.reset_index(drop=True), fit=False)
        sig, xi = np.full(len(A), self._sigma0), np.full(len(A), self._xi0)
        ls, lx = g["lambda_sigma"], g["lambda_sigma"] / g["lambda_ratio"]
        for (ts, vs), (tx, vx) in self._trees:
            sig = np.maximum(sig + ls * vs[ts.apply(A)], g["sigma_floor"])
            xi = np.clip(xi + lx * vx[tx.apply(A)], *g["xi_bounds"])
        return xi, sig * self.s0

    def sigma(self, X: pd.DataFrame) -> np.ndarray:
        return self.params(X)[1]

    def quantile(self, tau: float, X: pd.DataFrame) -> np.ndarray:
        xi, sigma = self.params(X)
        return _gpd_quantile_vec(self.u, xi, sigma, self.zeta, tau)
