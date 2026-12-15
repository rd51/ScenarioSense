"""S4 convergence maths: the commutator delta, the evidence-share x delta quadrant, the H6b agreement-only comparator.

This module holds the pre-registered maths only; the agents, DebateState and the LangGraph StateGraph belong in
`agents/` and `orchestration/` (owned by Aishwarya, CLAUDE.md §13). Those packages import from here, so the debate and
the H6 evaluation use one definition of d, delta and the quadrants. The interface is proposed in
`contracts/S4_interface.md`.

Pre-registered (prereg `composite_distance_d`, `convergence_protocol`; values are read from the YAML, never copied):
  - d: the composite distance in eval.metrics.composite_distance;
  - delta = d(a(P->Q), a(Q->P)): the same round run in both orders, compared on the arbiter's draft card;
  - quadrants: consolidate (delta <= max, evidence >= min), continue (delta > max, evidence >= min),
    expand (delta <= max, evidence < min: possible conformity), withhold (delta > max, evidence < min);
  - round cap 5.

NOT fixed by the pre-registration. These are marked PROPOSED and need an amendment before any H6b run:
  - the aggregation of delta across several ordered sensor pairs in one round (`aggregate_delta`, default "max");
  - what happens at the round cap (`next_step`: synthesis with a minority report, from CLAUDE.md §5).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from . import prereg
from .metrics import CardView, composite_distance

QUADRANTS = ("consolidate", "continue", "expand", "withhold")
PROPOSED_AGGREGATION = "max"     # conservative: the most order-dependent pair decides. NOT pre-registered.


@dataclass(frozen=True)
class Protocol:
    round_cap: int
    delta_max: float
    evidence_share_min: float
    weights: dict[str, float]

    @classmethod
    def from_prereg(cls, data: dict | None = None, **override) -> "Protocol":
        """Values from prereg/preregistration.yaml. `override` is for per-institution dials (CLAUDE.md §5): a run
        that uses one must record it; the H6 evaluation uses the pre-registered values only."""
        data = data or prereg.load()
        cp, d = data["convergence_protocol"], data["composite_distance_d"]
        p = cls(int(cp["round_cap"]), float(cp["delta_max"]), float(cp["evidence_share_min"]),
                {k: float(v) for k, v in d["weights"].items()})
        p = cls(**{**p.__dict__, **override})
        if not (p.round_cap >= 1 and 0 <= p.delta_max <= 1 and 0 <= p.evidence_share_min <= 1):
            raise ValueError(f"invalid protocol {p}")
        if abs(sum(p.weights.values()) - 1) > 1e-9:
            raise ValueError(f"composite-distance weights must sum to 1, got {p.weights}")
        return p

    @property
    def is_preregistered(self) -> bool:
        return self == Protocol.from_prereg()


def commutator_delta(forward: CardView, reverse: CardView, protocol: Protocol | None = None) -> float:
    """delta = d(a(P->Q), a(Q->P)): the arbiter's draft after the round run P-then-Q vs Q-then-P. 0 = order-free."""
    p = protocol or Protocol.from_prereg()
    return composite_distance(forward, reverse, p.weights)


def aggregate_delta(deltas: Sequence[float], how: str = PROPOSED_AGGREGATION) -> float:
    """One delta for a round with several ordered pairs. PROPOSED, not pre-registered (see module docstring)."""
    xs = [float(x) for x in deltas]
    if not xs or any(not math.isfinite(x) or x < 0 or x > 1 for x in xs):
        raise ValueError(f"deltas must be a non-empty list in [0, 1], got {deltas}")
    if how == "max":
        return max(xs)
    if how == "mean":
        return sum(xs) / len(xs)
    raise ValueError(f"unknown aggregation {how!r}")


def quadrant(delta: float, evidence_share: float | None, protocol: Protocol | None = None) -> str:
    """The pre-registered evidence-share x delta quadrant. No evidence share (no gated claims) counts as below min."""
    p = protocol or Protocol.from_prereg()
    if delta is None or not math.isfinite(delta):
        raise ValueError("delta is required - a round without a both-orders run has no commutator estimate")
    stable = delta <= p.delta_max
    grounded = evidence_share is not None and evidence_share >= p.evidence_share_min
    return {(True, True): "consolidate", (False, True): "continue",
            (True, False): "expand", (False, False): "withhold"}[(stable, grounded)]


@dataclass(frozen=True)
class Step:
    quadrant: str
    action: str          # synthesise | next_round | expand_evidence | withhold | synthesise_with_minority_report
    reason: str
    preregistered: bool  # False for the at-cap rule (a proposal awaiting amendment)


def next_step(delta: float, evidence_share: float | None, round_no: int, protocol: Protocol | None = None) -> Step:
    """What the graph does after round `round_no` (1-based). Each action follows its pre-registered quadrant name:
    consolidate -> synthesise; continue -> next cross-examination round; expand -> widen the evidence, then another
    round; withhold -> no card, the committee gets the debate log. At the round cap, an unresolved continue/expand
    goes to Arbiter synthesis with a minority report (CLAUDE.md §5). That cap rule is NOT pre-registered.
    Every path ends with the human committee (Orbit 2); nothing here decides."""
    p = protocol or Protocol.from_prereg()
    if round_no < 1:
        raise ValueError("rounds are 1-based")
    q = quadrant(delta, evidence_share, p)
    if q == "consolidate":
        return Step(q, "synthesise", "order-free and grounded", True)
    if q == "withhold":
        return Step(q, "withhold", "order-dependent and thinly evidenced: no card; the committee gets the debate log",
                    True)
    if round_no < p.round_cap:
        if q == "continue":
            return Step(q, "next_round", "order-dependent but grounded: another attributed cross-examination", True)
        return Step(q, "expand_evidence", "order-free but thinly evidenced (possible conformity): widen retrieval",
                    True)
    return Step(q, "synthesise_with_minority_report", f"round cap {p.round_cap} reached unresolved ({q}); "
                "rule from CLAUDE.md §5, not pre-registered", False)


def agreement_only(views: Sequence[CardView]) -> float:
    """H6b comparator: share of sensors agreeing on (event type, risk rating) with the modal pair. Only sensors that
    report both count; a sensor that reports neither is not "agreeing"."""
    pairs = [(v.event_type, v.risk_rating) for v in views]
    if not pairs:
        raise ValueError("no sensor views")
    reported = [x for x in pairs if x[0] is not None and x[1] is not None]
    if not reported:
        return 0.0
    return Counter(reported).most_common(1)[0][1] / len(pairs)


def fragile(final_forward: CardView, final_reversed: CardView, threshold: float = 0.25,
            protocol: Protocol | None = None) -> bool:
    """H6b secondary label: the final card changes by d > 0.25 when the whole debate is re-run in reversed order."""
    p = protocol or Protocol.from_prereg()
    return composite_distance(final_forward, final_reversed, p.weights) > threshold
