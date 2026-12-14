"""Single-LLM card: the H5 / H6a / H6c comparator "single LLM (sensor model, no retrieval)".

One call per trigger with the versioned prompt; no retrieval, no evidence gate, no other agents. Its severity band
and risk rating come from the LLM itself - that is what is being compared - so every card is labelled
`kind = "baseline_single_llm"` and must never be shown as a ScenarioSense card (CLAUDE.md §2.5).

Validation is strict and reported rather than silently fixed: an article id that is not a confirmed C 1/2026
article is moved to `invalid_articles`; a band that is not 0 < low <= high is dropped (and counts as missing in
the composite distance d); a rating outside 1..5 is dropped.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from ..data.basel import BASEL_L1
from ..eval import harness as H
from ..eval.metrics import CardView
from ..gcc.profile import load_profile
from ..llm import LLMCall, LLMClient, parse_json
from ..prompts import load_prompt
from . import config_sha256, load_config

_LIST = {"type": "array", "items": {"type": "string"}}
CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "event_type": {"type": "string", "enum": list(BASEL_L1)},
        "failure_paths": _LIST, "control_gaps": _LIST, "articles": _LIST, "assumptions": _LIST,
        "severity_band_usd": {"type": "object", "properties": {"low": {"type": "number"}, "high": {"type": "number"}},
                              "required": ["low", "high"]},
        "risk_rating": {"type": "integer", "minimum": 1, "maximum": 5},
        "claims": {"type": "array", "items": {"type": "object", "properties": {
            "claim": {"type": "string"}, "source": {"type": "string"}}, "required": ["claim", "source"]}},
    },
    "required": ["event_type", "failure_paths", "control_gaps", "articles", "severity_band_usd", "risk_rating",
                 "assumptions", "claims"],
}


@dataclass
class BaselineCard:
    event_id: str
    kind: str = "baseline_single_llm"
    event_type: str | None = None
    failure_paths: list[str] = field(default_factory=list)
    control_gaps: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)
    invalid_articles: list[str] = field(default_factory=list)
    band_low_usd: float | None = None
    band_high_usd: float | None = None
    risk_rating: int | None = None
    assumptions: list[str] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    numbers_from: str = "LLM, ungrounded (comparator only)"

    @property
    def band_mid(self) -> float | None:
        if self.band_low_usd is None:
            return None
        return math.sqrt(self.band_low_usd * self.band_high_usd)

    def view(self) -> CardView:
        return CardView(self.event_type, self.band_mid, frozenset(self.articles), self.risk_rating)


def _strings(v) -> list[str]:
    return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []


def parse_card(event_id: str, text: str, index) -> BaselineCard:
    card = BaselineCard(event_id)
    r = parse_json(text)
    if r is None:
        card.problems.append("unparseable reply")
        return card
    et = r.get("event_type")
    card.event_type = et if et in BASEL_L1 else None
    if et is not None and card.event_type is None:
        card.problems.append(f"event_type {et!r} is not a Basel L1 code")
    for k in ("failure_paths", "control_gaps", "assumptions"):
        setattr(card, k, _strings(r.get(k)))
    for a in _strings(r.get("articles")):
        art = index.get(a)
        (card.articles if art is not None and art.mappable else card.invalid_articles).append(a)
    if card.invalid_articles:
        card.problems.append(f"articles not in the confirmed index: {card.invalid_articles}")
    band = r.get("severity_band_usd") or {}
    lo, hi = band.get("low"), band.get("high")
    if all(isinstance(x, (int, float)) and math.isfinite(x) for x in (lo, hi)) and 0 < lo <= hi:
        card.band_low_usd, card.band_high_usd = float(lo), float(hi)
    else:
        card.problems.append(f"invalid severity band {band!r}")
    rr = r.get("risk_rating")
    if isinstance(rr, int) and not isinstance(rr, bool) and 1 <= rr <= 5:
        card.risk_rating = rr
    else:
        card.problems.append(f"invalid risk_rating {rr!r}")
    card.claims = [{"claim": str(c.get("claim", "")), "source": str(c.get("source", "none"))}
                   for c in r.get("claims", []) if isinstance(c, dict)]
    return card


@dataclass
class SingleLLMRun:
    cards: list[BaselineCard]
    calls: list[LLMCall]
    prompt: str
    prompt_sha256: str
    config_sha256: str
    seed: int


class SingleLLMCard:
    def __init__(self, client: LLMClient):
        self.client = client
        self.cfg = load_config()["single_llm_card"]
        agent, version = self.cfg["prompt"].split("/")
        self.prompt = load_prompt(agent, version)
        prof = load_profile(self.cfg["jurisdiction"])
        self.index = prof.regulatory.article_index
        self.jurisdiction = prof.name
        self._index_text = "\n".join(f"- {a.id} - {a.title}" for a in self.index.articles if a.mappable)

    def assess(self, proto: H.Protocol, df: pd.DataFrame, text_col: str = "text", id_col: str = "event_id",
               seed: int | None = None) -> SingleLLMRun:
        """One card per row. `seed` overrides the config seed for the H6a stability reruns (42-46)."""
        H.check_data(proto, df, llm_involved=True)
        opts = {**self.cfg["options"], **({"seed": seed} if seed is not None else {})}
        cut = self.cfg["max_input_chars"]
        cards, calls = [], []
        for eid, text in zip(df[id_col].astype(str), df[text_col].astype(str)):
            msgs = self.prompt.render(jurisdiction=self.jurisdiction, instrument=self.index.instrument or "",
                                      article_index=self._index_text, trigger=text[:cut])
            call = self.client.chat(msgs, schema=CARD_SCHEMA, options=opts, call_tag="single_llm_card")
            call.meta.update({"event_id": eid, "prompt": self.cfg["prompt"], "prompt_sha256": self.prompt.sha256,
                              "input_truncated": len(text) > cut})
            calls.append(call)
            card = parse_card(eid, "" if call.error else call.text, self.index)
            if call.error:
                card.problems.append(f"call failed: {call.error}")
            cards.append(card)
        return SingleLLMRun(cards, calls, self.cfg["prompt"], self.prompt.sha256, config_sha256(), opts["seed"])


def stability_views(runs: Sequence[SingleLLMRun]) -> list[list[CardView]]:
    """Per event, the CardViews across reruns - input to eval.metrics.stability (H6a)."""
    n = len(runs[0].cards)
    if any(len(r.cards) != n for r in runs):
        raise ValueError("reruns cover different events")
    return [[r.cards[i].view() for r in runs] for i in range(n)]
