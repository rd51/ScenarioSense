"""Kind-2 early warning: labels and features use no future data, the surge bar is trailing, look-ahead indicators
are refused, the cost-minimising threshold, a simulated leading indicator is found, and the live-score shape.
Simulated data only (labelled; never written to data/)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from scenariosense import paths
from scenariosense.models import kind2 as K


def _cov(days):
    cfg = K.load_config()
    return pd.DataFrame({c: 10.0 for c in K.indicator_columns(cfg)}, index=days)


def _small_cfg(**target):
    cfg = copy.deepcopy(K.load_config())
    cfg["data"]["start"] = "2001-01-01"
    cfg["target"]["surge"].update(trailing_years=1, **target)
    return cfg


def test_features_ignore_the_future_and_labels_ignore_the_past():
    cfg = _small_cfg(onset_only=False)
    days = pd.date_range("1999-06-01", "2003-01-01", freq="D")
    base = pd.DataFrame({"stream": "A", "date": pd.date_range("2000-01-01", "2002-06-01", freq="10D")})
    t = pd.DatetimeIndex([pd.Timestamp("2001-06-01")])
    p0 = K.build_panel(base, _cov(days), cfg, data_end="2003-01-01", origins=t)
    later = pd.concat([base, pd.DataFrame({"stream": "A", "date": [pd.Timestamp("2001-06-01")] * 50})])
    p1 = K.build_panel(later, _cov(days), cfg, data_end="2003-01-01", origins=t)
    feats = [c for c in p0.columns if c.startswith("log_") or c == "in_surge_now" or c == "surge_bar"]
    assert p0[feats].equals(p1[feats])                           # 50 events ON day t: not visible at t's start
    assert p0["y"].iloc[0] == 0 and p1["y"].iloc[0] == 1         # ... but they are in the label window
    earlier = pd.concat([base, pd.DataFrame({"stream": "A", "date": [pd.Timestamp("2001-05-31")] * 50})])
    p2 = K.build_panel(earlier, _cov(days), cfg, data_end="2003-01-01", origins=t)
    assert p2["log_count_30d"].iloc[0] > p0["log_count_30d"].iloc[0] and p2["in_surge_now"].iloc[0] == 1


def test_label_is_unknown_when_its_window_runs_past_the_data():
    cfg = _small_cfg(onset_only=False)
    days = pd.date_range("1999-06-01", "2003-01-01", freq="D")
    ev = pd.DataFrame({"stream": "A", "date": pd.date_range("2000-01-01", "2002-12-01", freq="5D")})
    o = pd.DatetimeIndex(["2002-09-01", "2002-11-01"])
    p = K.build_panel(ev, _cov(days), cfg, data_end="2002-12-15", origins=o)
    assert not np.isnan(p["y"].iloc[0]) and np.isnan(p["y"].iloc[1])


def test_onset_only_drops_origins_already_in_a_surge():
    days = pd.date_range("1999-06-01", "2003-01-01", freq="D")
    ev = pd.concat([pd.DataFrame({"stream": "A", "date": pd.date_range("2000-01-01", "2002-06-01", freq="10D")}),
                    pd.DataFrame({"stream": "A", "date": [pd.Timestamp("2001-05-20")] * 40})])
    t = pd.DatetimeIndex([pd.Timestamp("2001-06-01")])
    assert len(K.build_panel(ev, _cov(days), _small_cfg(onset_only=False), origins=t)) == 1
    assert len(K.build_panel(ev, _cov(days), _small_cfg(onset_only=True), origins=t)) == 0


def test_look_ahead_indicators_and_uae_are_refused():
    cfg = copy.deepcopy(K.load_config())
    cfg["features"]["leading_indicators"]["level"].append("USREC")
    with pytest.raises(ValueError, match="real-time"):
        K.build_panel(pd.DataFrame({"stream": ["A"], "date": [pd.Timestamp("2000-01-01")]}), _cov(
            pd.date_range("1999-01-01", "2001-01-01")), cfg)
    cfg = copy.deepcopy(K.load_config())
    cfg["data"]["regulators"].append("CBUAE")
    with pytest.raises(ValueError, match="L3"):
        K.event_streams(pd.DataFrame({"regulator": ["OCC"], "action_date": ["2020-01-01"]}), cfg)


def test_cost_threshold_minimises_ten_to_one_cost():
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
    p = np.array([.1, .2, .3, .4, .45, .5, .8, .9])
    thr = K.cost_threshold(y, p, 10.0)
    assert thr == pytest.approx(0.45)                             # catching every positive costs 1 false alarm
    assert K.expected_cost(y, p >= thr, 10.0) == pytest.approx(1 / 8)
    assert K.cost_threshold(np.zeros(4, int), np.array([.1, .2, .3, .4]), 10.0) == np.inf   # never alarm


def test_finds_a_simulated_leading_indicator():
    ev, cov = K.simulate(seed=1)
    r = K.backtest(K.build_panel(ev, cov))
    pooled = r["pooled"]
    assert pooled["auc_model"] > pooled["auc_baseline"] > 0.5
    assert pooled["auc_model"] > 0.8 and pooled["beats_trivial_policies"]
    assert r["status"] == "auxiliary - not a hypothesis"


def test_with_no_leading_signal_the_indicators_add_nothing():
    ev, cov = K.simulate(seed=2, effect=0.0)
    pooled = K.backtest(K.build_panel(ev, cov))["pooled"]
    lo, hi = pooled["auc_delta_ci95"]
    assert lo < 0 < hi + 0.02


def test_score_now_shape():
    ev, cov = K.simulate(seed=3)
    panel = K.build_panel(ev, cov, data_end=ev["date"].max() + pd.Timedelta(days=1))
    as_of = panel["t"].max()
    out = K.score_now(panel, as_of)
    assert {o["stream"] for o in out} <= {"A", "B"} and out
    for o in out:
        assert 0 <= o["p"] <= 1 and o["horizon_days"] == 90 and o["alarm"] == (o["p"] >= o["threshold"])
        assert o["model_ref"].startswith("Kind-2:") and "auxiliary" in o["note"]


@pytest.mark.skipif(not (paths.EVENTS_PARQUET.exists() and (paths.PROCESSED_DIR / "covariates_daily.parquet").exists()),
                    reason="no built event / covariate tables")
def test_real_panel_builds_us_only_without_look_ahead_columns():
    streams, info = K.event_streams()
    assert set(streams["stream"]) <= {"OCC", "FRB", "FinCEN", "SEC", "CFPB"}
    panel = K.build_panel(streams)
    assert len(panel) > 1000 and "USREC" not in panel.columns
    assert panel["y"].dropna().isin([0, 1]).all()
