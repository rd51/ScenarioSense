"""gbex comparator (H2): likelihood and derivatives vs references, boosting on a known conditional tail, no-signal
behaviour, guards. Simulated data only (labelled; never written to data/)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import genpareto

from scenariosense.baselines import tail as T
from scenariosense.eval.metrics import pinball_loss
from scenariosense.models.dl2 import simulate

NUM = ["STLFSI4", "T10Y3M", "VIXCLS", "USREC"]


@pytest.fixture
def fast(monkeypatch):
    cfg = copy.deepcopy(T.load_config())
    cfg["H2"]["gbex"]["max_trees"] = 300
    monkeypatch.setattr(T, "load_config", lambda: cfg)
    return cfg


def test_point_nll_matches_scipy_including_xi_near_zero_and_negative():
    z = np.array([0.1, 0.7, 2.5])
    for xi in (0.4, 2e-4, 0.0, -0.2):
        got = T.gpd_point_nll(np.full(3, 1.3), np.full(3, xi), z)
        assert np.allclose(got, -genpareto.logpdf(z, c=xi, scale=1.3), rtol=1e-5)
    out = T.gpd_point_nll(np.array([1.0]), np.array([-0.5]), np.array([5.0]))      # outside the support
    assert np.isfinite(out).all() and out[0] > 10


@pytest.mark.parametrize("xi", [0.5, 0.05, 5e-4, -0.2])
def test_derivatives_match_finite_differences(xi):
    z = np.array([0.2, 1.0, 1.8])
    s = np.full(3, 1.2)
    x = np.full(3, xi)
    g_s, h_s, g_x, h_x = T.gpd_derivatives(s, x, z)
    eps = 1e-5
    f = T.gpd_point_nll
    assert np.allclose(g_s, (f(s + eps, x, z) - f(s - eps, x, z)) / (2 * eps), rtol=1e-4, atol=1e-6)
    assert np.allclose(h_s, (f(s + eps, x, z) - 2 * f(s, x, z) + f(s - eps, x, z)) / eps ** 2, rtol=1e-3, atol=1e-4)
    if abs(xi) >= 1e-2:                                     # away from the series switch at |xi| = 1e-3
        assert np.allclose(g_x, (f(s, x + eps, z) - f(s, x - eps, z)) / (2 * eps), rtol=1e-4, atol=1e-6)
        assert np.allclose(h_x, (f(s, x + eps, z) - 2 * f(s, x, z) + f(s, x - eps, z)) / eps ** 2, rtol=1e-3, atol=1e-3)
    else:                                                   # the series: compare with xi -> 0 limits
        w = z / s
        assert np.allclose(g_x, w - w ** 2 / 2, atol=5e-3)


def test_boosting_finds_a_known_conditional_tail_and_beats_the_unconditional(fast):
    y, X, _, _ = simulate(n=6000, seed=1)
    yh, Xh, _, _ = simulate(n=6000, seed=9)
    g = T.GbexGPD(numeric=NUM, categorical=["regulator"]).fit(y, X)
    assert 0 < g.n_trees < fast["H2"]["gbex"]["max_trees"]
    assert g.report["cv_deviance_at_best"] < g.report["cv_deviance_at_0"]
    probe = pd.DataFrame({"regulator": ["A", "B"], "STLFSI4": 0.0, "T10Y3M": 0.0, "VIXCLS": 20.0, "USREC": 0.0})
    xi, sig = g.params(probe)
    assert sig[1] / sig[0] > 1.1                            # truth 2.0; gbex's small learning rate shrinks it
    u = T.UnconditionalGPD().fit(y)
    q_u = np.full(len(yh), float(np.ravel(u.quantile(0.99, 1))[0]))
    assert pinball_loss(yh, g.quantile(0.99, Xh), 0.99) < pinball_loss(yh, q_u, 0.99)


def test_with_no_covariate_signal_it_stays_near_the_unconditional_tail(fast):
    rng = np.random.default_rng(7)
    n = 5000
    y = np.concatenate([rng.lognormal(10, 1, n - 750), 3e5 + genpareto.rvs(0.3, scale=1e5, size=750, random_state=3)])
    rng.shuffle(y)
    X = pd.DataFrame({"regulator": rng.choice(["A", "B"], n), "STLFSI4": rng.normal(size=n),
                      "T10Y3M": rng.normal(size=n), "VIXCLS": rng.normal(20, 5, n), "USREC": 0.0})
    g = T.GbexGPD(numeric=NUM, categorical=["regulator"]).fit(y, X)
    flat = T._quantile(g.u, g.report["unconditional"]["xi"], g.report["unconditional"]["sigma"], g.zeta, 0.99)
    q = g.quantile(0.99, X.iloc[:300])
    assert np.all(np.abs(q / flat - 1) < 0.25), (q.min() / flat, q.max() / flat)


def test_guards(fast):
    y, X, _, _ = simulate(n=3000, seed=2)
    with pytest.raises(ValueError, match="L3"):
        T.GbexGPD(numeric=NUM, categorical=["regulator"]).fit(y, X, regulators=["OCC", "VARA"])
    with pytest.raises(T.InsufficientTailData):
        T.GbexGPD(numeric=NUM).fit(y[:200], X.iloc[:200])
    fast["H2"]["gbex"]["max_trees"] = 5
    g = T.GbexGPD(numeric=NUM, categorical=["regulator"]).fit(y, X)
    assert g.config_sha256 and set(g.report) >= {"n_trees", "sigma_clipped", "xi_clipped", "nonpositive_hessian_leaves"}
