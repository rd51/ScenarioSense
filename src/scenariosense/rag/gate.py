"""The evidence gate (CLAUDE.md §2.3 and §2.5; rules in config/rag.yaml `evidence_gate`).

A claim on a scenario card passes only if it can be traced:
    - it cites at least one chunk that exists AND is admissible for this card (time guard - no look-ahead), or it
      references a fitted-model output;
    - a cited factual claim carries a quote found verbatim (case/whitespace normalised) in a cited chunk;
    - every number in its text is in that quote, or equals a value of the fitted-model output it references
      ("every number on a card comes from a fitted model, never from the LLM");
    - a cited C 1/2026 article exists in the UAE article index with status confirmed.
The gate never judges whether a source *supports* a claim: it reports a lexical-overlap score for the annotators,
who verify support (prereg H5 traceability). Failed claims are kept with their reasons - the card shows them as
unsupported; they are never silently dropped.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

_ARTICLE = re.compile(r"\b(?:Art(?:icle)?s?\.?)\s*(\d{1,2}(?:\.\d{1,2}){0,3})", re.I)
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s*(?:%|percent|million|billion|bn|m\b|k\b)?", re.I)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to in and or for on by with at from as is was were be been are that this which its it "
            "their has have had not no".split())


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t or "")).strip().lower()


def numbers_in(text: str) -> list[float]:
    """Numbers in a claim, scaled (2.5 million -> 2.5e6); article references are not numbers."""
    t = _ARTICLE.sub(" ", str(text or ""))
    out = []
    for m in _NUMBER.finditer(t):
        raw = m.group(0).strip()
        num = re.match(r"[-+]?\d[\d,]*(?:\.\d+)?", raw).group(0).replace(",", "")
        try:
            v = float(num)
        except ValueError:
            continue
        unit = raw[len(re.match(r"[-+]?\d[\d,]*(?:\.\d+)?", raw).group(0)):].strip().lower()
        v *= {"million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "k": 1e3}.get(unit, 1.0)
        out.append(v)
    return out


def _close(a: float, b: float, rel: float = 0.005) -> bool:
    """Equal within display rounding: 0.5% relative, or 0.5 absolute for small values."""
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), 0.5 if max(abs(a), abs(b)) < 100 else 0)


def overlap(claim: str, quote: str) -> float:
    """Share of the claim's content words that occur in the quote (reported for annotators; never decides)."""
    c = {w for w in _WORD.findall(norm(claim)) if w not in _STOP}
    q = set(_WORD.findall(norm(quote)))
    return round(len(c & q) / len(c), 3) if c else 0.0


@dataclass
class Claim:
    text: str
    citations: list[str] = field(default_factory=list)       # chunk ids
    quote: str | None = None
    model_ref: str | None = None                             # e.g. "DL-2:<run>:q90"
    articles: list[str] = field(default_factory=list)        # C 1/2026 article ids the claim maps to
    quotes: dict[str, str] = field(default_factory=dict)     # per-source quotes {chunk_id: quote}; each must verify

    def __post_init__(self):
        for cid in self.quotes:
            if cid not in self.citations:
                self.citations.append(cid)


@dataclass
class GateResult:
    claim: Claim
    passed: bool
    reasons: list[str]
    support_overlap: float | None = None

    def as_dict(self) -> dict:
        return {"text": self.claim.text, "passed": self.passed, "reasons": self.reasons,
                "citations": self.claim.citations, "quote": self.claim.quote, "quotes": self.claim.quotes,
                "model_ref": self.claim.model_ref,
                "articles": self.claim.articles, "support_overlap": self.support_overlap}


class EvidenceGate:
    """Bound to one card: the index, the card's as_of date and the event being assessed (excluded from evidence)."""

    def __init__(self, index, as_of=None, exclude_event_id: str | None = None,
                 model_outputs: dict[str, Sequence[float]] | None = None, article_index=None):
        self.index, self.as_of, self.exclude = index, as_of, exclude_event_id
        self.model_outputs = {k: [float(v) for v in vs] for k, vs in (model_outputs or {}).items()}
        if article_index is None:
            from ..gcc.profile import load_profile

            article_index = load_profile("UAE").regulatory.article_index
        self.articles = article_index

    def _article_ok(self, a: str) -> bool:
        try:
            self.articles.require_mappable(a.split(".")[0])
            return True
        except Exception:                                   # noqa: BLE001 - unknown, blocked or unverified
            return False

    def check(self, c: Claim) -> GateResult:
        reasons: list[str] = []
        if not c.citations and not c.model_ref:
            reasons.append("no_source")
        chunks = []
        for cid in c.citations:
            row = self.index.get(cid)
            if row is None:
                reasons.append(f"unknown_chunk({cid})")
            elif not self.index.is_admissible(cid, self.as_of, self.exclude):
                reasons.append(f"inadmissible_source({cid}: dated on/after the card date or the assessed event itself)")
            else:
                chunks.append(row)
        if c.model_ref and c.model_ref not in self.model_outputs:
            reasons.append(f"unknown_model_output({c.model_ref})")
        quote_ok, verified = False, []
        if c.quotes:                                           # every cited source must contain its own quote
            rows = {r["chunk_id"]: r for r in chunks}
            for cid, q in c.quotes.items():
                if cid not in rows:
                    continue                                   # already reported as unknown / inadmissible
                if q and norm(q) in norm(rows[cid]["text"]):
                    verified.append(q)
                else:
                    reasons.append(f"quote_not_in_cited_source({cid})")
            quote_ok = bool(verified) and len(verified) == len(c.quotes)
        elif c.citations:
            if not c.quote:
                reasons.append("cited_claim_without_quote")
            else:
                quote_ok = any(norm(c.quote) in norm(r["text"]) for r in chunks)
                if quote_ok:
                    verified.append(c.quote)
                else:
                    reasons.append("quote_not_in_cited_source")
        allowed = [v for q in verified for v in numbers_in(q)] + self.model_outputs.get(c.model_ref or "", [])
        for v in numbers_in(c.text):
            if not any(_close(v, a) for a in allowed):
                reasons.append(f"unsourced_number({v:g})")
        for a in c.articles + _ARTICLE.findall(c.text):
            if not self._article_ok(a):
                reasons.append(f"unverified_article({a})")
        q_all = " ".join([c.quote or ""] + list(c.quotes.values())).strip()
        return GateResult(c, not reasons, reasons, overlap(c.text, q_all) if q_all else None)

    def run(self, claims: Sequence[Claim]) -> dict:
        res = [self.check(c) for c in claims]
        n = len(res)
        return {"claims": [r.as_dict() for r in res], "n_claims": n, "n_passed": sum(r.passed for r in res),
                "evidence_share": round(sum(r.passed for r in res) / n, 4) if n else None}
