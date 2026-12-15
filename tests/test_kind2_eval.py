"""Kind-2 evaluation runner on models.kind2.simulate (synthetic rows; a known leading indicator)."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from scenariosense.eval import harness as H
from scenariosense.eval import kind2 as E
from scenariosense.eval import prereg
from scenariosense.models import kind2 as K


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def test_report_pooled_per_stream_and_reading(proto):
    ev, cov = E.simulate(seed=1)
    out = E.run(proto, {"surge": (ev, cov)})
    p = out["primary"]
    assert out["status"] == p["status"] == "auxiliary - not a hypothesis"
    assert "outcome" not in p and out["alternative"]["note"].startswith("not run")
    assert p["pooled"]["auc_model"] > p["pooled"]["auc_baseline"]
    assert p["reading"]["leading_indicators_add_signal"] is True and p["reading"]["useful_as_alarm"] is True
    assert set(p["per_stream"]) == {"A", "B"}
    a = p["per_stream"]["A"]
    assert a["positives"] >= 10 and set(a["auc"]) == {"baseline", "model"} and 0 <= a["share_origins_bar_0"] <= 1
    assert sum(s["rows"] for s in p["per_stream"].values()) == p["pooled"]["rows"]


def test_no_signal_reads_as_no_signal(proto):
    ev, cov = E.simulate(seed=2, effect=0.0)
    r = E.evaluate(proto, ev, cov)["reading"]
    assert r["leading_indicators_add_signal"] is False


def test_a_stream_below_the_positive_minimum_gets_no_auc(proto, monkeypatch):
    cfg = E.load_config()
    cfg["report"]["min_positives_per_stream"] = 10 ** 6                      # no stream can reach it
    monkeypatch.setattr(E, "load_config", lambda: cfg)
    ev, cov = E.simulate(seed=1)
    p = E.evaluate(proto, ev, cov)
    for s in p["per_stream"].values():
        assert s["auc"].startswith("not reported") and set(s["cost"]) >= {"model", "baseline", "never_alarm"}


def test_guards(proto):
    ev, cov = E.simulate(seed=3, years=12)
    with pytest.raises(ValueError, match="primary"):
        E.run(proto, {"severe_penalty": (ev, cov)})
    with pytest.raises(H.ProtocolError):
        E.evaluate(proto, ev.assign(is_synthetic=False), cov)               # synthetic mode takes flagged rows only
    with pytest.raises(H.ProtocolError, match="L3"):
        E.evaluate(proto, ev.assign(stream="DFSA"), cov)
    with pytest.raises(H.ProtocolError, match="never saved"):
        E.save({"mode": "synthetic"})
    with pytest.raises(H.ProtocolError, match="never logged"):
        E.log({"mode": "synthetic"})


def test_real_mode_holds_the_data_cut():
    real = H.Protocol(prereg.load(), "test-sha", "real")                      # stands in for an approved protocol
    ev, cov = E.simulate(seed=4, years=12)
    shift = pd.Timestamp("2027-06-30") - ev["date"].max()                       # move the history past the cut
    ev = ev.assign(date=ev["date"] + shift, is_synthetic=False)
    cov = cov.set_axis(cov.index + shift)
    cfg = copy.deepcopy(K.load_config())
    cfg["data"]["start"] = str((cov.index.min() + pd.DateOffset(years=6)).date())
    cfg["backtest"]["first_origin_year"] = int(cfg["data"]["start"][:4]) + 2
    r = E.evaluate(real, ev, cov, cfg)
    assert r["data_end"] == "2026-11-27" and r["events_after_data_cut_dropped"] > 0
