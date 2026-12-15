"""S4 convergence maths (eval/convergence.py) against the pre-registered values."""

from __future__ import annotations

import pytest

from scenariosense.eval import convergence as V
from scenariosense.eval import prereg
from scenariosense.eval.metrics import CardView


def card(et="CPBP", mid=1e6, arts=("7",), rr=3):
    return CardView(et, mid, frozenset(arts), rr)


@pytest.fixture
def P():
    return V.Protocol.from_prereg()


def test_protocol_values_come_from_the_preregistration(P):
    cp = prereg.load()["convergence_protocol"]
    assert (P.round_cap, P.delta_max, P.evidence_share_min) == (cp["round_cap"], cp["delta_max"],
                                                                cp["evidence_share_min"])
    assert P.is_preregistered and sum(P.weights.values()) == pytest.approx(1)
    dial = V.Protocol.from_prereg(delta_max=0.10)
    assert not dial.is_preregistered
    with pytest.raises(ValueError):
        V.Protocol.from_prereg(round_cap=0)


def test_delta_is_zero_for_order_free_rounds_and_grows_with_order_dependence(P):
    assert V.commutator_delta(card(), card(), P) == 0
    assert V.commutator_delta(card(), card(et="EF"), P) == pytest.approx(0.25)
    assert V.commutator_delta(card(arts=("7",)), card(arts=("7", "5")), P) == pytest.approx(0.125)
    assert V.commutator_delta(card(mid=1e6), card(mid=1e8), P) == pytest.approx(0.25)   # capped at one decade x2
    assert V.commutator_delta(card(rr=1), card(rr=5), P) == pytest.approx(0.25)
    assert V.commutator_delta(card(), card(mid=None), P) == pytest.approx(0.25)          # silence is not agreement


@pytest.mark.parametrize("delta, ev, q", [
    (0.15, 0.6, "consolidate"),          # both boundaries inclusive, as written in the prereg
    (0.16, 0.6, "continue"),
    (0.0, 0.59, "expand"),
    (0.5, 0.1, "withhold"),
    (0.0, None, "expand"),               # no gated claims = no evidence
])
def test_quadrants_follow_the_preregistered_boundaries(P, delta, ev, q):
    assert V.quadrant(delta, ev, P) == q


def test_quadrant_needs_a_delta(P):
    with pytest.raises(ValueError):
        V.quadrant(float("nan"), 0.9, P)


def test_next_step_before_and_at_the_round_cap(P):
    assert V.next_step(0.0, 0.9, 1, P).action == "synthesise"
    assert V.next_step(0.5, 0.9, 1, P).action == "next_round"
    assert V.next_step(0.0, 0.2, 1, P).action == "expand_evidence"
    w = V.next_step(0.5, 0.2, 1, P)
    assert w.action == "withhold" and w.preregistered
    cap = V.next_step(0.5, 0.9, P.round_cap, P)
    assert cap.action == "synthesise_with_minority_report" and not cap.preregistered
    assert V.next_step(0.0, 0.9, P.round_cap, P).action == "synthesise"
    with pytest.raises(ValueError):
        V.next_step(0.0, 0.9, 0, P)


def test_aggregation_is_explicit_and_checked():
    assert V.aggregate_delta([0.1, 0.3]) == 0.3 and V.PROPOSED_AGGREGATION == "max"
    assert V.aggregate_delta([0.1, 0.3], "mean") == pytest.approx(0.2)
    for bad in ([], [1.2], [float("nan")]):
        with pytest.raises(ValueError):
            V.aggregate_delta(bad)


def test_agreement_only_counts_silent_sensors_as_not_agreeing():
    assert V.agreement_only([card(), card(), card(et="EF")]) == pytest.approx(2 / 3)
    assert V.agreement_only([card(), card(rr=None), card(rr=None)]) == pytest.approx(1 / 3)
    assert V.agreement_only([card(et=None, rr=None)]) == 0.0


def test_fragility_label_uses_the_025_threshold(P):
    assert not V.fragile(card(), card(et="EF"), protocol=P)              # d = 0.25, not > 0.25
    assert V.fragile(card(), card(et="EF", rr=5), protocol=P)
