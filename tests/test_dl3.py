"""DL-3 Transformer Hawkes: exact likelihood pieces vs brute force, recovery of a known branching ratio, no-signal
behaviour, held-out comparison with a homogeneous Poisson process, guards, persistence, and the shared H3 sequence.
Simulated data only (labelled; never written to data/)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest
import torch

from scenariosense import paths
from scenariosense.models import dl3 as D


@pytest.fixture
def cfg():
    c = copy.deepcopy(D.load_config())
    c["training"].update(ensemble_seeds=[42], max_epochs=250, patience=30)
    c["branching"]["draws"] = 200
    return c


def _brute(t, k, n, P, beta, pi, a, b, cov):
    lam = []
    for j in range(len(t)):
        s = sum(n[i] * P[i, k[j]] * sum(pi[m] * beta[m] * math.exp(-beta[m] * (t[j] - t[i])) for m in range(len(beta)))
                for i in range(len(t)) if t[i] < t[j])
        lam.append(s)
    comp = np.zeros(P.shape[1])
    for kk in range(P.shape[1]):
        for i in range(len(t)):
            if t[i] >= b:
                continue
            lo = min(max(a, cov[kk], t[i]), b)
            comp[kk] += n[i] * P[i, kk] * sum(pi[m] * (math.exp(-beta[m] * (lo - t[i])) - math.exp(-beta[m] * (b - t[i])))
                                             for m in range(len(beta)))
    return np.array(lam), comp


def test_exact_likelihood_pieces_match_brute_force_with_ties():
    rng = np.random.default_rng(0)
    t = np.sort(np.concatenate([rng.uniform(0, 50, 25), [10.5, 10.5, 10.5]]))      # a three-way tie
    k = rng.integers(0, 2, len(t))
    n = rng.uniform(0.1, 0.9, len(t))
    P = rng.dirichlet([1, 1], len(t))
    beta, pi = np.array([0.5, 0.05]), np.array([0.3, 0.7])
    cov = np.array([0.0, 12.0])
    want_lam, want_comp = _brute(t, k, n, P, beta, pi, 5.0, 40.0, cov)
    T = torch.tensor(t, dtype=torch.float64)
    got = D.log_excitation(T, torch.tensor(k), torch.tensor(np.log(n)), torch.tensor(np.log(P)),
                           torch.tensor(beta), torch.tensor(np.log(pi))).exp().numpy()
    first = want_lam == 0
    assert np.allclose(got[~first], want_lam[~first], rtol=1e-9) and np.all(got[first] == 0)
    comp = D.excitation_compensator(T, torch.tensor(np.log(n)), torch.tensor(np.log(P)), torch.tensor(beta),
                                    torch.tensor(np.log(pi)), 5.0, 40.0, torch.tensor(cov)).numpy()
    assert np.allclose(comp, want_comp, rtol=1e-9)


def test_net_starts_next_to_a_poisson_process():
    c = D.load_config()
    net = D.THPNet(2, 3, c["model"], np.log([0.1, 0.2]))
    log_n, log_p = net.offspring(torch.arange(10, dtype=torch.float64), torch.zeros(10, dtype=torch.long),
                                 torch.ones(10), torch.zeros(10, 3))
    assert torch.allclose(log_n.exp(), torch.full((10,), c["model"]["n_init"], dtype=torch.float64), atol=1e-6)
    assert torch.allclose(net.beta(), torch.tensor(c["model"]["kernel"]["beta_init_per_day"], dtype=torch.float64),
                          rtol=1e-4)


def _poisson_terms(ev_tr, ev_te, a, b):
    out = 0.0
    for r, g in ev_te.groupby("regulator"):
        tr = ev_tr[ev_tr["regulator"] == r]
        rate = len(tr) / (a - math.floor(tr["t"].min()))
        out += len(g) * math.log(rate) - rate * (b - a)
    return out


def test_recovers_branching_and_beats_poisson_held_out(cfg):
    ev, z, truth = D.simulate(T=7000, n=0.5, seed=1, cfg=cfg)
    a, b = 5000.0, 7000.0
    m = D.TransformerHawkes(cfg=cfg).fit(ev, z, end=a)
    br = m.branching
    assert 0.25 < br["spectral_radius"] < 0.75, br                     # truth 0.5; early stopping shrinks it
    assert br["ci95"][0] <= br["spectral_radius"] <= br["ci95"][1]
    terms, info = m.loglik_terms(ev, z, a, b)
    assert len(terms) == int(((ev.t >= a) & (ev.t < b)).sum())
    assert terms["term"].sum() == pytest.approx(info["loglik"], rel=1e-9)
    assert info["loglik"] > _poisson_terms(ev[ev.t < a], ev[(ev.t >= a) & (ev.t < b)], a, b)


def test_on_poisson_data_the_branching_ratio_stays_small(cfg):
    ev, z, _ = D.simulate(T=7000, n=0.0, seed=2, cfg=cfg)
    m = D.TransformerHawkes(cfg=cfg).fit(ev, z)
    assert m.branching["spectral_radius"] < 0.2, m.branching


def test_guards(cfg):
    ev, z, _ = D.simulate(T=3000, seed=3, cfg=cfg)
    with pytest.raises(ValueError, match="L3"):
        D.TransformerHawkes(cfg=cfg).fit(ev.assign(regulator=ev["regulator"].replace("A", "DFSA")), z)
    with pytest.raises(ValueError, match="synthetic"):
        D.TransformerHawkes(cfg=cfg).fit(ev.assign(is_synthetic=True), z)
    with pytest.raises(ValueError, match="covariates missing"):
        D.TransformerHawkes(cfg=cfg).fit(ev, z.iloc[:20])
    m = D.TransformerHawkes(cfg=cfg).fit(ev, z, end=2000)
    with pytest.raises(ValueError, match="not in the fitted model"):
        m.loglik_terms(ev.assign(regulator="C"), z, 2000, 3000)


def test_save_load_round_trip_and_hash_check(cfg, tmp_path):
    cfg["training"]["max_epochs"] = 20
    ev, z, _ = D.simulate(T=3000, seed=4, cfg=cfg)
    m = D.TransformerHawkes(cfg=cfg).fit(ev, z, end=2000)
    d = m.save(tmp_path / "run")
    back = D.TransformerHawkes.load(d)
    t1, _ = m.loglik_terms(ev, z, 2000, 3000)
    t2, _ = back.loglik_terms(ev, z, 2000, 3000)
    assert np.allclose(t1["term"], t2["term"])
    raw = bytearray((d / D.WEIGHTS).read_bytes())
    raw[-1] ^= 1
    (d / D.WEIGHTS).write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="hash"):
        D.TransformerHawkes.load(d)


# ----------------------------------------------------------------------------- shared H3 sequence and z panel


def _events():
    base = {"is_synthetic": False, "is_enforcement": True, "date_precision": "day"}
    rows = [("E1", "OCC", "2020-03-15", {}), ("E2", "OCC", "2020-03-15", {}), ("E3", "SEC", "2020-03-15", {}),
            ("E4", "FRB", "2020-03-16", {"is_enforcement": False}), ("E5", "OCC", "2020-03-17", {"is_synthetic": True}),
            ("E6", "DFSA", "2020-03-17", {}), ("E7", "OCC", "1989-01-05", {}),
            ("E8", "CFPB", "2020-04-01", {"date_precision": "month"})]
    return pd.DataFrame([{**base, "event_id": i, "regulator": r, "action_date": d, **o} for i, r, d, o in rows])


def test_sequence_batches_ties_and_counts_every_exclusion():
    seq, info = D.event_sequence(_events())
    assert list(seq["regulator"]) == ["OCC", "SEC"] and list(seq["mark"]) == [2.0, 1.0]
    t_expect = (pd.Timestamp("2020-03-15") - pd.Timestamp("1990-02-01")) / pd.Timedelta(days=1) + 0.5
    assert seq["t"].iloc[0] == pytest.approx(t_expect)
    ex = info["excluded"]
    assert ex["regulator not in the H3 list"] == 1 and ex["synthetic"] == 1
    assert ex["not an enforcement action"] == 1 and ex["date not known to the day"] == 1
    assert ex["before the start date or undated"] == 1
    jit, _ = D.event_sequence(_events(), ties="jitter")
    assert len(jit) == 3 and (jit["mark"] == 1).all()
    assert ((jit["t"] >= math.floor(t_expect)) & (jit["t"] < math.floor(t_expect) + 1)).all()


def test_sequence_refuses_a_uae_regulator_in_the_config():
    cfg = copy.deepcopy(D.load_config())
    cfg["data"]["regulators"].append("VARA")
    with pytest.raises(ValueError, match="L3"):
        D.event_sequence(_events(), cfg=cfg)


def test_z_panel_is_lagged_and_forward_fills_at_most_three_months():
    idx = pd.date_range("1990-01-31", periods=6, freq="ME")
    cfg = D.load_config()
    cov = pd.DataFrame({s: [1.0, 2, 3, 4, 5, 6] for s in cfg["covariates"]["series"]}, index=idx)
    z = D.z_panel(cov)
    assert z.loc[pd.Period("1990-02", "M"), "GPR"] == 1.0          # February uses January's value
    assert z.loc[pd.Period("1990-07", "M"), "GPR"] == 6.0          # June's last value, one month on
    assert z.loc[pd.Period("1990-10", "M"), "GPR"] == 6.0          # carried 3 months past June
    assert pd.Period("1990-11", "M") not in z.index or z.loc[pd.Period("1990-11", "M")].isna().all()


@pytest.mark.skipif(not (paths.EVENTS_PARQUET.exists() and (paths.PROCESSED_DIR / "covariates_monthly.parquet").exists()),
                    reason="no built event / covariate tables")
def test_real_sequence_is_us_only_and_covered_by_z():
    seq, info = D.event_sequence()
    assert len(seq) > 0 and set(seq["regulator"]) <= {"OCC", "FRB", "FinCEN", "SEC", "CFPB"}
    z = D.z_panel()
    months = pd.PeriodIndex(pd.Timestamp("1990-02-01") + pd.to_timedelta(seq["t"], unit="D"), freq="M")
    assert not z.reindex(months.unique()).isna().any().any()
