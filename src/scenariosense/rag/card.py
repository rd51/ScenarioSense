"""S3 scenario card: retrieve -> generate -> gate (config/card.yaml, prompts/scenario_card/v1.md).

1. Retrieve precedents dated before the trigger (UAE first, then US) and the whole C 1/2026 article index, through
   the pre-registered time guard (the assessed event and its document are excluded).
2. One LLM call returns event type, failure paths (controlled FP codes), control gaps, article mapping and
   assumptions - each item with per-source verbatim quotes. The LLM gives no amounts, frequencies or ratings.
3. Every item goes through the evidence gate. Items that fail are kept on the card as `unsupported`, with reasons;
   only items that pass count as the card's content. evidence_share = passed / all items.

Numbers: the severity band, frequency and risk rating come from DL-2 / DL-3 only (CLAUDE.md §2.5). They are not
built yet, so the card carries no such number and says why. Event type is DL-1's prediction when a DL-1 predictor
is supplied, otherwise the LLM's evidence-cited proposal (flagged). Dissent log and the commutator delta come from
the S4 debate (not built yet) and are marked as not run.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from .. import paths
from ..data.basel import BASEL_L1
from ..eval.metrics import CardView
from ..llm import LLMCall, LLMClient, parse_json
from ..prompts import load_prompt
from ..repro import sha256_file
from .gate import Claim, EvidenceGate, numbers_in

CONFIG = paths.CONFIG_DIR / "card.yaml"
FP_YAML = paths.CONFIG_DIR / "annotation" / "failure_paths_v1.yaml"
TRIGGER = "TRIGGER"
KIND = "scenariosense_card_s3_v1"

_EVID = {"type": "array", "items": {"type": "object", "properties": {
    "source": {"type": "string"}, "quote": {"type": "string"}}, "required": ["source", "quote"]}}
CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "event_type": {"type": "object", "properties": {"code": {"type": "string", "enum": list(BASEL_L1)},
                                                         "evidence": _EVID}, "required": ["code", "evidence"]},
        "failure_paths": {"type": "array", "items": {"type": "object", "properties": {
            "code": {"type": "string"}, "statement": {"type": "string"}, "evidence": _EVID},
            "required": ["code", "statement", "evidence"]}},
        "control_gaps": {"type": "array", "items": {"type": "object", "properties": {
            "statement": {"type": "string"}, "evidence": _EVID}, "required": ["statement", "evidence"]}},
        "articles": {"type": "array", "items": {"type": "object", "properties": {
            "article": {"type": "string"}, "statement": {"type": "string"}, "evidence": _EVID},
            "required": ["article", "statement", "evidence"]}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["event_type", "failure_paths", "control_gaps", "articles", "assumptions"],
}


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def failure_path_codes() -> dict[str, dict]:
    return yaml.safe_load(FP_YAML.read_text(encoding="utf-8"))["codes"]


def retrieve(index, rcfg: dict, trigger: str, as_of=None, exclude_event_id: str | None = None) -> list[dict]:
    """Precedents dated before `as_of` (UAE first, then US; the assessed event excluded) plus every regulation chunk.
    Shared by the S3 card and the H5 "LLM + raw retrieval" comparator, so both are offered the same sources."""
    q = trigger[: rcfg["query_chars"]]
    rows = []
    for coll, k in (("uae_precedents", rcfg["uae_precedents_k"]), ("us_precedents", rcfg["us_precedents_k"])):
        for h in index.search(q, k=k, as_of=as_of, exclude_event_id=exclude_event_id, collections=[coll]):
            rows.append({**h.as_dict()})
    reg = index.chunks[index.chunks["collection"] == "regulation"]
    rows += [{**row, "action_date": None, "score": None} for row in reg.to_dict("records")]
    return rows


def sources_text(rows: list[dict], max_chars: int) -> str:
    out = []
    for s in rows:
        label = ("Regulation" if s["collection"] == "regulation" else
                 f"{'UAE' if s['collection'] == 'uae_precedents' else 'US'} precedent | {s['regulator']} | "
                 f"{str(s['action_date'])[:10]}")
        out.append(f"[{s['chunk_id']}] {label}\n{str(s['text'])[:max_chars]}")
    return "\n\n".join(out)


class _WithTrigger:
    """The index plus the trigger text as source TRIGGER (always admissible: it is the event being assessed)."""

    def __init__(self, index, trigger_row: dict):
        self.index, self.trigger = index, trigger_row

    def get(self, cid: str):
        return self.trigger if cid == TRIGGER else self.index.get(cid)

    def is_admissible(self, cid: str, as_of=None, exclude_event_id=None) -> bool:
        return cid == TRIGGER or self.index.is_admissible(cid, as_of, exclude_event_id)


@dataclass
class ScenarioCard:
    event_id: str
    as_of: str | None
    trigger_source_url: str
    kind: str = KIND
    event_type: str | None = None
    event_type_source: str | None = None
    failure_paths: list[dict] = field(default_factory=list)
    control_gaps: list[dict] = field(default_factory=list)
    articles: list[dict] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    unsupported: list[dict] = field(default_factory=list)
    precedents: list[dict] = field(default_factory=list)
    severity_band_usd: dict | None = None
    severity_status: str = ""
    frequency_status: str = ""
    risk_rating: int | None = None
    risk_status: str = ""
    evidence_share: float | None = None
    n_items: int = 0
    dissent_log: list | None = None
    commutator_delta: float | None = None
    debate_status: str = "not run - single-pass S3 card (the S4 agent debate is not built yet)"
    problems: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def view(self) -> CardView:
        return CardView(self.event_type, None, frozenset(a["article"] for a in self.articles), self.risk_rating)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        def ev(it):
            return "; ".join(f"[{s}] \"{q}\"" for s, q in it.get("quotes", {}).items())
        L = [f"# Scenario card - {self.event_id}", "",
             f"*{self.kind}* - card date {self.as_of or '-'} - trigger source: {self.trigger_source_url}", "",
             "> Decision support only. A human risk committee decides; this card decides nothing.", "",
             f"*LLM cutoff check:* {self.provenance.get('llm_cutoff', {}).get('note', '-')}", "",
             f"**Event type:** {self.event_type or 'not supported by the evidence'} ({self.event_type_source or '-'})",
             "", f"**Severity band:** {self.severity_status}", f"**Frequency:** {self.frequency_status}",
             f"**Risk rating:** {self.risk_status}", "",
             f"**Evidence share:** {self.evidence_share if self.evidence_share is not None else '-'} "
             f"({self.n_items} items, {len(self.unsupported)} unsupported)", "", "## Failure paths"]
        L += [f"- **{f['code']}** {f['statement']}  \n  {ev(f)}" for f in self.failure_paths] or ["- none supported"]
        L += ["", "## Control gaps"] + ([f"- {c['statement']}  \n  {ev(c)}" for c in self.control_gaps]
                                      or ["- none supported"])
        L += ["", "## CBUAE C 1/2026 articles"] + ([f"- **Art. {a['article']}** {a['statement']}  \n  {ev(a)}"
                                                   for a in self.articles] or ["- none supported"])
        L += ["", "## Assumptions"] + ([f"- {a}" for a in self.assumptions] or ["- none stated"])
        L += ["", "## Unsupported (rejected by the evidence gate)"] + (
            [f"- [{u['section']}] {u.get('code') or ''} {u['statement']} - {', '.join(u['reasons'])}"
             for u in self.unsupported] or ["- none"])
        L += ["", "## Precedents retrieved"] + [
            f"- [{p['chunk_id']}] {p['regulator']} {p['action_date'] or ''} - {p['source_url']}" for p in self.precedents]
        L += ["", f"**Dissent log / commutator delta:** {self.debate_status}", ""]
        return "\n".join(L)


def cutoff_status(model: str, as_of) -> dict:
    """Is the card date after the model's documented training cutoff (config/llm_models.yaml)? Before it, the model
    may have seen the outcome: such a card shows the process, not out-of-sample skill (CLAUDE.md §6, §9)."""
    try:
        from ..llm_registry import load_registry

        e = load_registry().get(model)
    except Exception as x:  # noqa: BLE001 - reported, never hidden
        return {"model_cutoff": None, "post_cutoff": None, "note": f"registry unavailable: {x}"}
    cut = e.cutoff_date if e is not None else None
    if cut is None or as_of is None:
        return {"model_cutoff": str(cut) if cut else None, "post_cutoff": None,
                "note": "unknown - no documented cutoff or no card date"}
    post = pd.Timestamp(as_of).date() > cut
    return {"model_cutoff": str(cut), "post_cutoff": post,
            "note": "post-cutoff: the model cannot have seen this event" if post else
            "PRE-cutoff: the model may have seen this event and its outcome - demo of the process only, not evidence of skill"}


def _quotes(evidence) -> dict[str, str]:
    out: dict[str, str] = {}
    for e in evidence or []:
        if isinstance(e, dict) and str(e.get("source", "")).strip():
            out.setdefault(str(e["source"]).strip(), str(e.get("quote", "")).strip())
    return out


class ScenarioCardGenerator:
    def __init__(self, client: LLMClient, index, cfg: dict | None = None,
                 dl1_predict: Callable[[str], tuple[str, dict]] | None = None, dl1_ref: str | None = None,
                 audit=None, band_predict: Callable[[str, str, object], dict | None] | None = None):
        from ..gcc.profile import load_profile

        self.client, self.index, self.cfg = client, index, cfg or load_config()
        agent, version = self.cfg["prompt"].split("/")
        self.prompt = load_prompt(agent, version)
        prof = load_profile(self.cfg["jurisdiction"])
        self.articles = prof.regulatory.article_index
        self.jurisdiction = prof.name
        self.fp = failure_path_codes()
        self._fp_text = "\n".join(f"- {k} - {v['name']}: {v['definition']}" for k, v in self.fp.items())
        self.dl1_predict, self.dl1_ref = dl1_predict, dl1_ref
        self.audit = audit          # observability.audit.AuditLog; None = no audit trail (tests, dry runs)
        # (event_id, trigger, as_of) -> {low, high, level, model_ref} from a FITTED severity model (DL-2), or None.
        # The band is a number on the card, so it must name its model (CLAUDE.md 2.5); a band without one is refused.
        self.band_predict = band_predict

    # --- retrieval
    def sources(self, trigger: str, as_of=None, exclude_event_id: str | None = None) -> list[dict]:
        return retrieve(self.index, self.cfg["retrieval"], trigger, as_of, exclude_event_id)

    def _sources_text(self, rows: list[dict]) -> str:
        return sources_text(rows, self.cfg["retrieval"]["source_max_chars"])

    # --- one card
    def assess(self, event_id: str, trigger: str, as_of=None, source_url: str = "", proto=None) -> tuple[ScenarioCard, LLMCall]:
        if proto is not None:
            from ..eval import harness as H

            H.check_data(proto, pd.DataFrame({"event_id": [event_id], "action_date": [as_of]}), llm_involved=True)
        trigger = str(trigger)[: self.cfg["trigger_max_chars"]]
        as_of_s = str(pd.Timestamp(as_of).date()) if as_of is not None else None
        src = self.sources(trigger, as_of, event_id)
        msgs = self.prompt.render(jurisdiction=self.jurisdiction, instrument=self.articles.instrument or "",
                                  fp_codes=self._fp_text, trigger_date=as_of_s or "unknown", trigger=trigger,
                                  sources=self._sources_text(src))
        call = self.client.chat(msgs, schema=CARD_SCHEMA, options=self.cfg["options"], call_tag="scenario_card")
        call.meta.update({"event_id": event_id, "prompt": self.cfg["prompt"], "prompt_sha256": self.prompt.sha256})
        card = ScenarioCard(event_id, as_of_s, source_url)
        card.precedents = [{k: s.get(k) for k in ("chunk_id", "collection", "regulator", "action_date", "source_url",
                                                  "score", "amount_usd")}
                           for s in src if s["collection"] != "regulation"]
        card.severity_status = "not available - DL-2 (fitted severity model) is not built; no band is shown"
        if self.band_predict is not None:
            b = self.band_predict(event_id, trigger, as_of)
            if b is not None:
                if not str(b.get("model_ref", "")).startswith("DL-2:"):
                    raise ValueError("a severity band must come from DL-2 and name its model_ref ('DL-2:<run>')")
                card.severity_band_usd = {k: b[k] for k in ("low", "high", "level", "model_ref")}
                card.severity_status = (f"{b['model_ref']}: {round(100 * b['level'])}% band; penalty proxy, "
                                        "not loss (CLAUDE.md 7)")
            else:
                card.severity_status = "not available - DL-2 returned no band for this trigger"
        card.frequency_status = "not available - DL-3 (fitted frequency model) is not built; no frequency is shown"
        card.risk_status = "not available - derived from the fitted band and frequency once DL-2/DL-3 exist"
        card.provenance = {"card_config_sha256": sha256_file(CONFIG), "prompt": self.cfg["prompt"],
                           "prompt_sha256": self.prompt.sha256, "model": call.model, "model_digest": call.model_digest,
                           "options": self.cfg["options"], "messages_sha256": call.messages_sha256,
                           "rag_manifest": {k: v for k, v in getattr(self.index, "manifest", {}).items()
                                            if k.endswith("sha256") or k.startswith("embedding")},
                           "sources_offered": [s["chunk_id"] for s in src], "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        card.provenance["llm_cutoff"] = cutoff_status(call.model, as_of)
        r = None if call.error else parse_json(call.text)
        if r is None:
            card.problems.append(f"call failed: {call.error}" if call.error else "unparseable reply")
        else:
            self._fill(card, r, trigger, source_url, as_of, event_id)
        if self.audit is not None:
            self._audit(card, call, src, trigger, as_of_s, event_id)
        return card, call

    def _audit(self, card: ScenarioCard, call: LLMCall, src: list[dict], trigger: str, as_of: str | None,
               event_id: str) -> None:
        """Four linked S5 records: retrieval -> LLM call -> gate -> card (the card refers to the other three)."""
        from ..repro import sha256_text

        log, run = self.audit, card.provenance["generated_at"]
        ret = log.append("retrieval", {"as_of": as_of, "exclude_event_id": event_id,
                                       "trigger_sha256": sha256_text(trigger),
                                       "rag_manifest": card.provenance["rag_manifest"],
                                       "sources": [{k: s.get(k) for k in ("chunk_id", "collection", "source_url",
                                                                          "doc_sha256", "score")} for s in src]},
                         layer="S3", actor="rag.index", subject=event_id, run_id=run)
        llm = log.append("llm_call", json.loads(call.to_json()), layer="S3", actor=f"llm:{call.model}",
                         subject=event_id, run_id=run, refs=[ret["hash"]])
        items = [{k: i.get(k) for k in ("section", "code", "statement", "quotes", "passed", "reasons")}
                 for i in card.failure_paths + card.control_gaps + card.articles + card.unsupported]
        gate = log.append("evidence_gate", {"items": items, "evidence_share": card.evidence_share,
                                            "n_items": card.n_items, "problems": card.problems},
                          layer="S5", actor="rag.gate", subject=event_id, run_id=run, refs=[ret["hash"], llm["hash"]])
        card.provenance["audit"] = {"log": log.name, "retrieval": ret["hash"], "llm_call": llm["hash"],
                                    "evidence_gate": gate["hash"]}
        rec = log.append("scenario_card", card.to_dict(), layer="S3", actor="rag.card", subject=event_id, run_id=run,
                         refs=[ret["hash"], llm["hash"], gate["hash"]])
        card.provenance["audit"]["card_record"] = rec["hash"]

    def _fill(self, card: ScenarioCard, r: dict, trigger: str, source_url: str, as_of, event_id: str) -> None:
        trow = {"chunk_id": TRIGGER, "text": trigger, "source_url": source_url, "collection": "trigger"}
        gate = EvidenceGate(_WithTrigger(self.index, trow), as_of, event_id, article_index=self.articles)
        results = []

        def judge(section: str, statement: str, evidence, code: str | None = None, extra: list[str] | None = None,
                  articles: list[str] | None = None) -> dict:
            res = gate.check(Claim(statement, quotes=_quotes(evidence), articles=articles or []))
            reasons = list(extra or []) + res.reasons
            item = {"section": section, "code": code, "statement": statement, "quotes": res.claim.quotes,
                    "passed": not reasons, "reasons": reasons, "support_overlap": res.support_overlap}
            results.append(item)
            if reasons:
                card.unsupported.append(item)
            return item

        et = r.get("event_type") or {}
        code = et.get("code") if isinstance(et, dict) else None
        it = judge("event_type", f"Basel L1 event type {code}", et.get("evidence") if isinstance(et, dict) else None,
                   code, [] if code in BASEL_L1 else [f"not_a_basel_l1_code({code})"])
        llm_type = code if it["passed"] else None
        if self.dl1_predict is not None:
            card.event_type, probs = self.dl1_predict(trigger)
            card.event_type_source = f"DL-1 {self.dl1_ref or ''}".strip()
            card.provenance["dl1_probabilities"] = probs
            card.provenance["llm_event_type_proposal"] = llm_type
        else:
            card.event_type = llm_type
            card.event_type_source = "LLM proposal, evidence-cited (DL-1 not supplied)" if llm_type else None
        for f in r.get("failure_paths") or []:
            if not isinstance(f, dict):
                continue
            c = str(f.get("code", "")).strip().upper()
            it = judge("failure_path", str(f.get("statement", "")).strip(), f.get("evidence"), c,
                       [] if c in self.fp else [f"unknown_failure_path_code({c})"])
            if it["passed"]:
                card.failure_paths.append(it)
        for g in r.get("control_gaps") or []:
            if isinstance(g, dict):
                it = judge("control_gap", str(g.get("statement", "")).strip(), g.get("evidence"))
                if it["passed"]:
                    card.control_gaps.append(it)
        for a in r.get("articles") or []:
            if isinstance(a, dict):
                art = str(a.get("article", "")).strip().removeprefix("Art.").removeprefix("Article").strip()
                it = judge("article", str(a.get("statement", "")).strip(), a.get("evidence"), art, articles=[art])
                if it["passed"]:
                    it["article"] = art
                    card.articles.append(it)
        for s in r.get("assumptions") or []:
            s = str(s).strip()
            if not s:
                continue
            bad = [f"number_in_assumption({v:g})" for v in numbers_in(s)]
            item = {"section": "assumption", "code": None, "statement": s, "quotes": {}, "passed": not bad,
                    "reasons": bad, "support_overlap": None}
            results.append(item)
            (card.unsupported.append(item) if bad else card.assumptions.append(s))
        card.n_items = len(results)
        card.evidence_share = round(sum(i["passed"] for i in results) / len(results), 4) if results else None


def save_card(card: ScenarioCard, call: LLMCall, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or paths.ROOT / "artifacts" / "cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{card.event_id}-{time.strftime('%Y%m%d-%H%M%S')}"
    (out_dir / f"{stem}.json").write_text(json.dumps({"card": card.to_dict(), "call": json.loads(call.to_json())},
                                                     indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(card.to_markdown(), encoding="utf-8")
    return out_dir / f"{stem}.md"
