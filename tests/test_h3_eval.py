"""H3 evaluation runner on dl3.simulate's known Hawkes process (synthetic rows; one ensemble seed for speed)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from scenariosense.eval import h3
from scenariosense.eval import harness as H
from scenariosense.eval import prereg
from scenariosense.models import dl3


@pytest.fixture
def cfg():
    c = copy.deepcopy(dl3.load_config())
    c["training"].update(ensemble_seeds=[42], max_epochs=250, patience=30)
    c["branching"].update(draws=50)
    return c


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def test_origins_models_and_decision(proto, cfg):
    seq, z, _ = h3.simulate(T=7000, n=0.5, seed=1, cfg=cfg)
    out = h3.run(proto, {"batch": seq, "jitter": seq}, z, years=[2005, 2008], dl3_cfg=cfg)
    p = out["primary"]
    d = p["details"]
    assert p["outcome"] in ("supported", "not_supported")
    assert [r["origin"] for r in d["per_origin"]] == [2005, 2008]
    assert set(d["per_origin_mean_delta"]) == {"2005", "2008"}
    assert d["best_poisson"] in h3.POISSON
    assert set(d["loglik_totals"]) == {"DL-3", *h3.POISSON}
    assert d["loglik_totals"]["DL-3"] > d["loglik_totals"][d["best_poisson"]]      # truth is self-exciting
    assert d["branching_ratio"] < 1 and "early stopping" in d["branching_detail"]["ci_note"]
    assert out["sensitivity_jitter"]["outcome"].startswith("sensitivity_only")


def test_poisson_terms_sum_to_the_window_loglik(cfg):
    seq, z, _ = h3.simulate(T=4000, n=0.0, seed=3, cfg=cfg)
    t0 = pd.Timestamp(cfg["data"]["start"])
    a, b = 3000.0, 3365.0
    train, held = seq[seq.t < a], seq[(seq.t >= a) & (seq.t < b)].sort_values(["t", "regulator"])
    regs = ["A", "B"]
    starts = [float(math.floor(train.loc[train.regulator == r, "t"].min())) for r in regs]
    terms, ll = h3._poisson_terms("homogeneous Poisson", train, held, regs, starts, t0, a, b, z)
    want = 0.0
    for r, c in zip(regs, starts):
        rate = (train.regulator == r).sum() / (a - c)
        want += (held.regulator == r).sum() * np.log(rate) - rate * (b - a)
    assert terms.sum() == pytest.approx(ll, rel=1e-9)
    assert ll == pytest.approx(want, rel=1e-6)
    nt, nll = h3._poisson_terms("non-homogeneous Poisson", train, held, regs, starts, t0, a, b, z)
    assert len(nt) == len(held) and nt.sum() == pytest.approx(nll, rel=1e-9)


def test_an_origin_too_early_to_fit_is_reported(proto, cfg):
    seq, z, _ = h3.simulate(T=3000, n=0.3, seed=2, cfg=cfg)
    ev = h3.evaluate(proto, seq, z, years=[1990], dl3_cfg=cfg)
    assert ev["outcome"] == "not_testable"
    assert ev["skipped"][0]["origin"] == 1990 and "DL-3 not fitted" in ev["skipped"][0]["reason"]


def test_guards(proto, cfg):
    seq, z, _ = h3.simulate(T=2000, n=0.3, seed=4, cfg=cfg)
    with pytest.raises(ValueError, match="batch"):
        h3.run(proto, {"jitter": seq}, z)
    real = H.Protocol(prereg.load(), "test-sha", "real")                       # stands in for an approved protocol
    with pytest.raises(H.ProtocolError, match="overdispersion"):
        h3.run(real, {"batch": seq.assign(is_synthetic=False)}, z)
    with pytest.raises(H.ProtocolError):
        h3.evaluate(proto, seq.assign(is_synthetic=False), z, dl3_cfg=cfg)     # synthetic mode takes synthetic rows only
    with pytest.raises(H.ProtocolError, match="never saved"):
        h3.save({"mode": "synthetic"})
