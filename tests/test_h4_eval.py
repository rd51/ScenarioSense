"""H4 evaluation runner on simulated US / UAE tables (synthetic rows; the transfer assumption on or off)."""

from __future__ import annotations

import pandas as pd
import pytest

from scenariosense.eval import h4
from scenariosense.eval import harness as H
from scenariosense.eval import prereg


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def test_reweighting_wins_when_the_assumption_holds_and_uae_data_is_thin(proto):
    us, uae = h4.simulate(shared=True, seed=0)                                 # ~30 UAE events before the origin
    out = h4.run(proto, us, uae)
    p = out["primary"]
    d = p["details"]
    assert p["outcome"] == "supported", d["jsd"]
    assert set(d["difference_vs"]) == set(h4.COMPARATORS)
    assert d["origin"] == "2024-01-01" and d["n_test"] > 50 and d["effective_sample_size"] > 0
    assert d["support_gap"]["uae_sectors_without_us_events"] == []
    assert set(out["descriptive"]) == {"2021", "2022", "2023", "2025"}
    assert all(v["outcome"].startswith("descriptive") for v in out["descriptive"].values())


def test_with_plenty_of_earlier_uae_events_uae_only_is_hard_to_beat(proto):
    us, uae = h4.simulate(shared=True, uae_share_before=0.75, seed=0)       # ~300 earlier UAE events
    p = h4.run(proto, us, uae)["primary"]
    assert p["outcome"] == "not_supported"                                     # an honest null, reported as such
    assert p["details"]["difference_vs"]["UAE-only"]["ci_high"] >= 0


def test_not_supported_when_type_given_sector_differs(proto):
    us, uae = h4.simulate(shared=False, seed=0)
    p = h4.run(proto, us, uae)["primary"]
    assert p["outcome"] == "not_supported"
    assert max(r["jsd"] for r in p["details"]["stability_before_origin"]) > 0.05       # the assumption test sees it


def test_no_look_ahead_and_the_support_gap(proto):
    us, uae = h4.simulate(seed=1)
    us = us[us["entity_sector"] != "insurance"]                                # a UAE sector the US never has
    late = pd.to_datetime(uae["action_date"]) >= "2024-01-01"
    r1 = h4.at_origin(proto, us, uae, "2024-01-01")
    uae2 = uae.copy()
    uae2.loc[late, "entity_sector"] = "banking"                                # change only post-origin sectors
    r2 = h4.at_origin(proto, us, uae2, "2024-01-01")
    assert r1["details"]["mixes"]["reweighted"] == r2["details"]["mixes"]["reweighted"]
    gap = r1["details"]["support_gap"]
    assert gap["uae_sectors_without_us_events"] == ["insurance"] and gap["share_of_uae_exposure"] > 0
    assert "insurance" in r1["details"]["capped_sectors"]


def test_test_window_and_guards(proto):
    us, uae = h4.simulate(seed=2)
    r = h4.at_origin(proto, us, uae, "2027-01-01")                             # after the data cut: nothing to test
    assert r["outcome"] == "not_testable" and "test window" in r["reason"]
    with pytest.raises(H.ProtocolError, match="L3"):
        h4.at_origin(proto, us.assign(regulator="DFSA"), uae, "2024-01-01")
    with pytest.raises(ValueError, match="Basel L1"):
        h4.at_origin(proto, us.assign(label="XX"), uae, "2024-01-01")
    real = H.Protocol(prereg.load(), "test-sha", "real")                       # stands in for an approved protocol
    with pytest.raises(H.ProtocolError, match="TEAM DECISION"):
        h4.run(real, us.assign(is_synthetic=False), uae.assign(is_synthetic=False))
    with pytest.raises(H.ProtocolError, match="never saved"):
        h4.save({"mode": "synthetic"})
