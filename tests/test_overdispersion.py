"""H3 overdispersion prerequisite: detects gamma-mixed counts, does not flag Poisson counts, separates
covariate-explained variance from excess variance, and runs only behind the protocol guard. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scenariosense.eval import overdispersion as O
from scenariosense.eval.harness import ProtocolError, open_protocol
from scenariosense.models import dl3


@pytest.fixture(scope="module")
def proto():
    return open_protocol("synthetic")


def test_detects_overdispersed_counts(proto):
    ev, z = O.simulate_events(overdispersed=True, seed=1)
    r = O.run(proto, ev, z)
    for reg in ("OCC", "SEC"):
        b = r["per_regulator"][reg]["batches"]
        assert b["dispersion_index"] > 1.5
        assert b["cameron_trivedi_homogeneous"]["p_one_sided"] < 0.01
        assert b["cameron_trivedi_vs_nhpp"]["p_one_sided"] < 0.01
    assert all(v["reject"] for v in r["holm"]["batches"].values())


def test_poisson_counts_are_not_flagged_and_batching_is_conservative(proto):
    ev, z = O.simulate_events(overdispersed=False, seed=1)
    r = O.run(proto, ev, z)
    for reg in ("OCC", "SEC"):
        row = r["per_regulator"][reg]
        assert row["events"]["cameron_trivedi_homogeneous"]["p_one_sided"] > 0.05
        assert 0.7 < row["events"]["dispersion_index"] < 1.3
        # collapsing same-day events into batches can only REMOVE variance: batches never invent overdispersion
        assert row["batches"]["dispersion_index"] <= row["events"]["dispersion_index"]


def test_covariate_driven_rate_is_explained_by_the_nhpp_mean(proto):
    cfg = dl3.load_config()
    rng = np.random.default_rng(5)
    n = 240
    start = pd.Timestamp(cfg["data"]["start"])
    months = pd.period_range(start, periods=n + 2, freq="M")
    z = pd.DataFrame(rng.normal(size=(n + 2, len(cfg["covariates"]["series"]))), index=months,
                     columns=cfg["covariates"]["series"])
    lam = 8.0 * np.exp(0.8 * z["VIXCLS"].to_numpy()[:n])
    rows = []
    for m, k in zip(months[:n], rng.poisson(lam)):
        rows += [{"regulator": "OCC", "action_date": m.start_time + pd.Timedelta(hours=int(h))}
                 for h in rng.integers(0, 24 * m.days_in_month, k)]
    ev = pd.DataFrame(rows).assign(is_synthetic=True, is_enforcement=True, date_precision="day")
    ev["event_id"] = [f"SYN-{i}" for i in range(len(ev))]
    row = O.run(proto, ev, z)["per_regulator"]["OCC"]["events"]
    assert row["cameron_trivedi_homogeneous"]["p_one_sided"] < 0.01        # looks overdispersed ...
    assert row["cameron_trivedi_vs_nhpp"]["p_one_sided"] > 0.05            # ... but the macro rate explains it


def test_guards(proto):
    ev, z = O.simulate_events(seed=2)
    with pytest.raises(ProtocolError, match="refuses real events"):
        O.run(proto, ev.assign(is_synthetic=False), z)
    with pytest.raises(ProtocolError):
        O.save(O.run(proto, ev, z))                                         # synthetic results are never saved
    with pytest.raises(Exception, match="approved|sign off"):
        open_protocol("real")                                               # prereg still pending sign-off


def test_monthly_counts_use_full_months_and_count_marks():
    seq = pd.DataFrame({"regulator": "OCC", "date": pd.to_datetime(["2020-01-05", "2020-01-05", "2020-03-10",
                                                                    "2020-04-02"]),
                        "mark": [1.0, 1.0, 3.0, 1.0]}).drop_duplicates(["regulator", "date"])
    mc = O.monthly_counts(seq, "OCC", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-04-01"))
    assert list(mc.index.astype(str)) == ["2020-01", "2020-02", "2020-03"]                 # April excluded
    assert list(mc["batches"]) == [1, 0, 1] and list(mc["events"]) == [1.0, 0.0, 3.0]


def test_summary_for_h3_is_compact_and_hashed(proto):
    ev, z = O.simulate_events(seed=3)
    s = O.summary_for_h3(O.run(proto, ev, z))
    assert s["primary_unit"] == "batches" and s["prereg_sha256"] and s["mode"] == "synthetic"
    assert set(s["per_regulator"]["OCC"]) == {"dispersion_index", "homogeneous", "vs_nhpp"}
