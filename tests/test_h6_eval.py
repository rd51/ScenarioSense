"""H6a / H6b / H6c evaluation runner on simulated debate outputs (contract-shaped; never evidence)."""

from __future__ import annotations

import pytest

from scenariosense.eval import h6
from scenariosense.eval import harness as H
from scenariosense.eval import prereg
from scenariosense.eval.metrics import CardView


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def test_h6a_and_h6c_on_simulated_reruns(proto):
    ev, views, recs, ann = h6.simulate_a(n=40, seed=0)
    out = h6.run(proto, ev, views, recs, ann)
    a, c = out["H6a"], out["H6c"]
    assert a["outcome"] == "supported", a["details"]
    assert set(a["details"]["comparators"]) == {"single LLM", "LLM without evidence gate"}
    assert a["details"]["means"]["stability"]["7-agent"] > a["details"]["means"]["stability"]["single LLM"]
    assert "lower bound" in a["details"]["lower_bound_note"]
    assert c["outcome"] == "supported" and len([k for k in c["details"] if " - " in k]) == 4
    assert out["H6b"]["outcome"] == "not_run"


def test_h6c_fails_when_three_agents_match_seven(proto):
    ev, views, recs, ann = h6.simulate_a(n=40, seed=1, noise={"7-agent": 0.1, "3-agent": 0.1, "single LLM": 0.35,
                                                              "LLM without evidence gate": 0.3},
                                         skill={"7-agent": 0.8, "3-agent": 0.8, "single LLM": 0.45,
                                                "LLM without evidence gate": 0.5})
    assert h6.decide_c(proto, ev, views, recs, ann)["outcome"] == "not_supported"     # no degradation to measure


def test_missing_reruns_are_counted(proto):
    ev, views, recs, ann = h6.simulate_a(n=40, seed=2)
    views[(ev.event_id[0], "7-agent")] = views[(ev.event_id[0], "7-agent")][:3]
    _, s, counts = h6.a_scores(ev, views, recs, ann, ["7-agent", "single LLM"])
    assert counts["events_short_of_reruns"]["7-agent"] == 1 and s["7-agent"][0] != s["7-agent"][0]   # NaN


def test_h6b_detects_and_reads_debate_state(proto):
    cases = h6.simulate_b(seed=0)
    r = h6.decide_b(proto, cases, protocol_sha256="sim-protocol")
    d = r["details"]
    assert r["outcome"] == "supported" and d["auc_delta"] > d["auc_agreement_only"]
    assert "design_deviation" not in d and "auc_delta" in d["secondary_fragility"]
    weak = h6.simulate_b(separation=0.0, seed=1)
    assert h6.decide_b(proto, weak, protocol_sha256="sim-protocol")["outcome"] == "not_supported"

    v = {"event_type": "CPBP", "band_mid": None, "articles": ["7"], "risk_rating": 3}
    state = {"commutator_estimates": [{"round": 1, "delta": 0.4}, {"round": 2, "delta": 0.1},
                                      {"round": 2, "delta": 0.2}],
             "sensor_outputs": [{"round": 2, "view": v}, {"round": 2, "view": v},
                                {"round": 2, "view": {**v, "risk_rating": 4}}, {"round": 1, "view": None}]}
    delta, agree = h6.case_scores(state)
    assert delta == 0.2 and agree == pytest.approx(2 / 3)                      # last round only; max of its pairs


def test_h6b_guards(proto):
    cases = h6.simulate_b(seed=2)
    cases[3]["injection_sha256"] = "edited-later"
    with pytest.raises(H.ProtocolError, match="hashed injection protocol"):
        h6.decide_b(proto, cases, protocol_sha256="sim-protocol")
    with pytest.raises(H.ProtocolError, match="does not exist"):
        h6.decide_b(proto, h6.simulate_b(seed=2))                             # no protocol file written yet
    real = H.Protocol(prereg.load(), "test-sha", "real")                       # stands in for an approved protocol
    with pytest.raises(H.ProtocolError):
        h6.decide_b(real, h6.simulate_b(seed=2), protocol_sha256="sim-protocol")
    with pytest.raises(H.ProtocolError, match="never saved"):
        h6.save({"mode": "synthetic"})
    assert h6.as_view({"event_type": "IF", "articles": ["7"]}) == CardView("IF", None, frozenset({"7"}), None)
