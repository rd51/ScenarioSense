"""DL-2 neural conditional GPD: loss vs scipy, recovery of a known conditional tail, no-signal behaviour, guards,
persistence, and the shared H2 severity frame. Simulated data only (labelled; never written to data/)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import genpareto

from scenariosense import paths
from scenariosense.baselines.tail import InsufficientTailData, _quantile
from scenariosense.models import dl2 as D


@pytest.fixture
def cfg():
    c = copy.deepcopy(D.load_config())
    c["training"].update(ensemble_seeds=[42, 43], max_epochs=1500, patience=150, lr=0.01)
    return c


def test_loss_matches_scipy_including_xi_near_zero_and_negative():
    for xi in (0.4, 1e-6, -0.2):
        z = np.array([0.1, 0.5, 1.0, 2.0])
        ls = np.log(1.3)
        want = -genpareto.logpdf(z, c=xi, scale=1.3).mean()
        got = float(D.gpd_nll(torch.full((4,), xi), torch.full((4,), ls), torch.tensor(z, dtype=torch.float32)))
        assert got == pytest.approx(want, rel=1e-4)
    # outside the support (xi < 0, z > sigma/|xi|): finite, large, never NaN
    bad = D.gpd_nll(torch.tensor([-0.5]), torch.tensor([0.0]), torch.tensor([5.0]))
    assert torch.isfinite(bad) and float(bad) > 1e3


def test_quantile_matches_the_baseline_formula():
    for xi in (0.3, 0.0, -0.1):
        assert D.gpd_quantile(1e5, np.array([xi]), np.array([2e5]), 0.1, 0.99)[0] == pytest.approx(
            _quantile(1e5, xi, 2e5, 0.1, 0.99), rel=1e-6)
    with pytest.raises(ValueError):
        D.gpd_quantile(1.0, np.array([0.1]), np.array([1.0]), 0.1, 0.5)


def test_the_net_starts_at_the_unconditional_tail():
    net = D.GPDNet(5, [8], 0.0, [-0.49, 2.0], xi0=0.3, log_nu0=np.log(2.0 * 1.3))
    xi, ls = net(torch.randn(7, 5))
    assert torch.allclose(xi, torch.full((7,), 0.3), atol=1e-5)
    assert torch.allclose(torch.exp(ls), torch.full((7,), 2.0), atol=1e-4)


def test_recovers_a_known_conditional_tail(cfg):
    y, X, dates, truth = D.simulate(n=6000, seed=1)
    m = D.NeuralGPD(cfg=cfg).fit(y, X, dates, regulators=["OCC"] * len(y))
    assert m.flags == [] or all("incomplete" not in f for f in m.flags)
    assert all(h["val_nll"] < h["val_nll_unconditional"] for h in m.history)
    probe = pd.DataFrame({"regulator": ["A", "B"], "entity_sector": "banking", "action_type": "monetary_penalty",
                          "basel_L1_dl1": "CPBP", "STLFSI4": 0.0, "T10Y3M": 0.0, "VIXCLS": 20.0, "USREC": 0.0})
    xi, sigma = m.params(probe)
    ratio = float(np.mean(sigma[:, 1] / sigma[:, 0]))
    assert 1.4 < ratio < 2.8, ratio                                   # truth: 2.0
    lo, hi = probe.copy(), probe.copy()
    lo["STLFSI4"], hi["STLFSI4"] = -1.5, 1.5
    assert float(np.mean(m.params(hi)[0])) > float(np.mean(m.params(lo)[0]))   # xi rises with stress
    q = m.quantile(0.99, probe)
    assert q[1] > q[0] > m.u


def test_with_no_covariate_signal_it_stays_near_the_classical_tail(cfg):
    rng = np.random.default_rng(7)
    n = 5000
    y = np.concatenate([rng.lognormal(10, 1, n - 750), 3e5 + genpareto.rvs(0.3, scale=1e5, size=750, random_state=3)])
    rng.shuffle(y)
    X = pd.DataFrame({"regulator": rng.choice(["A", "B"], n), "entity_sector": "banking",
                      "action_type": "monetary_penalty", "basel_L1_dl1": "CPBP", "STLFSI4": rng.normal(size=n),
                      "T10Y3M": rng.normal(size=n), "VIXCLS": rng.normal(20, 5, n), "USREC": 0.0})
    dates = pd.Series(pd.date_range("2000-01-01", periods=n, freq="D"))
    m = D.NeuralGPD(cfg=cfg).fit(y, X, dates)
    q = m.quantile(0.99, X.iloc[:200])
    from scenariosense.baselines.tail import _quantile as q0
    flat = q0(m.u, m.unconditional["xi"], m.unconditional["sigma"], m.zeta, 0.99)
    assert np.all(np.abs(q / flat - 1) < 0.25), (q.min() / flat, q.max() / flat)


def test_guards(cfg):
    y, X, dates, _ = D.simulate(n=3000, seed=2)
    X2 = X.copy()
    X2.loc[0, "regulator"] = "DFSA"
    with pytest.raises(ValueError, match="L3"):
        D.NeuralGPD(cfg=cfg).fit(y, X2, dates)
    with pytest.raises(InsufficientTailData):
        D.NeuralGPD(cfg=cfg).fit(y[:200], X.iloc[:200], dates[:200])
    with pytest.raises(ValueError, match="same length"):
        D.NeuralGPD(cfg=cfg).fit(y, X, dates[:10])
    m = D.NeuralGPD(cfg=cfg).fit(y, X.assign(basel_L1_dl1=None), dates)
    assert "incomplete_covariates(basel_L1_dl1)" in m.flags


def test_save_load_round_trip_and_hash_check(cfg, tmp_path):
    cfg["training"].update(ensemble_seeds=[42], max_epochs=200)
    y, X, dates, _ = D.simulate(n=3000, seed=3)
    m = D.NeuralGPD(cfg=cfg).fit(y, X, dates)
    d = m.save(tmp_path / "run")
    back = D.NeuralGPD.load(d)
    assert np.allclose(back.quantile(0.99, X.iloc[:50]), m.quantile(0.99, X.iloc[:50]))
    raw = bytearray((d / D.WEIGHTS).read_bytes())
    raw[-1] ^= 1
    (d / D.WEIGHTS).write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="hash"):
        D.NeuralGPD.load(d)


# ----------------------------------------------------------------------------- shared H2 frame


def _events():
    base = {"is_synthetic": False, "amount_is_aggregate": False, "amount_kind": "penalty", "jurisdiction": "US",
            "entity_sector": "banking", "action_type": "monetary_penalty", "amount_usd": 1e6}
    rows = [("E1", "OCC", "2020-03-15", {}), ("E2", "FRB", "2020-04-02", {}),
            ("E3", "CFPB", "2020-03-15", {}),                                  # not in the prereg list
            ("E4", "OCC", "2020-03-15", {"amount_kind": "restitution"}),
            ("E5", "OCC", "2020-03-15", {"amount_is_aggregate": True}),
            ("E6", "OCC", "2020-03-15", {"is_synthetic": True}),
            ("E7", "OCC", "2020-03-15", {"amount_usd": None}),
            ("E8", "DFSA", "2020-03-15", {})]                                  # UAE: never in the tail frame
    return pd.DataFrame([{**base, "event_id": i, "regulator": r, "action_date": d, **o} for i, r, d, o in rows])


def _cov():
    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    return pd.DataFrame({"CPIAUCSL": [100, 101, 102, 103, 104, 105], "STLFSI4": [1, 2, 3, 4, 5, 6],
                         "T10Y3M": 0.5, "VIXCLS": [np.nan] * 6, "USREC": 0.0}, index=idx)


def test_frame_counts_every_exclusion_and_lags_the_macro_state():
    cfg = copy.deepcopy(D.load_config())
    cfg["data"]["cpi"]["base"] = "2020-06"
    df, info = D.severity_frame(_events(), _cov(), cfg=cfg)
    assert list(df["event_id"]) == ["E1", "E2"]
    ex = info["excluded"]
    assert ex["regulator not in the H2 list"] == 2 and ex["amount kind not a penalty"] == 1
    assert ex["aggregate amount"] == 1 and ex["synthetic"] == 1 and ex["no amount"] == 1
    assert df.loc[0, "y"] == pytest.approx(1e6 * 105 / 102)                    # March CPI -> June base
    assert df.loc[0, "STLFSI4"] == 2 and df.loc[1, "STLFSI4"] == 3            # previous month's value
    assert info["incomplete_covariates"] == ["basel_L1_dl1"]
    df2, info2 = D.severity_frame(_events(), _cov(), dl1_pred={"E1": "CPBP", "E2": "EF"}, cfg=cfg)
    assert info2["incomplete_covariates"] == [] and list(df2["basel_L1_dl1"]) == ["CPBP", "EF"]


def test_frame_refuses_a_uae_regulator_in_the_config():
    cfg = copy.deepcopy(D.load_config())
    cfg["data"]["regulators"].append("CBUAE")
    with pytest.raises(ValueError, match="L3"):
        D.severity_frame(_events(), _cov(), cfg=cfg)


@pytest.mark.skipif(not (paths.EVENTS_PARQUET.exists() and (paths.PROCESSED_DIR / "covariates_monthly.parquet").exists()),
                    reason="no built event / covariate tables")
def test_real_frame_is_us_only_and_flags_the_missing_dl1_covariate():
    df, info = D.severity_frame()
    assert len(df) > 0 and not set(df["regulator"]) & {"CBUAE", "DFSA", "VARA", "FSRA", "CFPB"}
    assert "basel_L1_dl1" in info["incomplete_covariates"]
