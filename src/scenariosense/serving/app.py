"""S6 API (config/serving.yaml). Runs the models live per request and serves no stored numbers.

Endpoints
  GET  /health                         what is available (tables, index, LLM role configured, audit chain status)
  GET  /events, /events/{id}           source records from DuckDB, each with its source_url
  POST /retrieve                       time-guarded hybrid retrieval (live)
  POST /gate                           the evidence gate on caller-supplied claims (live)
  POST /cards                          an evidence-gated S3 scenario card, generated now; audit-logged
  GET  /audit/{log}/verify | /trace/{subject} | /lineage/{hash}
  POST /committee/decisions            record a HUMAN committee decision on a card (the system never decides)
  GET  /committee/decisions            decisions recorded for a card

Orbit 2 (on-loop): nothing here acts on a card. Orbit 3 (autonomous) is refused at start-up (CLAUDE.md §2.8, §5).
Local-only by default (127.0.0.1): there is no authentication layer yet.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .. import __version__ as _VERSION  # noqa: N812
from . import store as S

DISCLAIMER = "Decision support only. A human risk committee decides; this system never decides."


# ----------------------------------------------------------------------------- dependencies


@dataclass
class Services:
    """Lazily built dependencies; tests inject fakes through the factories."""
    cfg: dict = field(default_factory=S.load_config)
    store_factory: Callable[[], S.Store] | None = None
    index_factory: Callable[[], object] | None = None
    llm_factory: Callable[[], object] | None = None
    audit_factory: Callable[[str], object] | None = None
    _cache: dict = field(default_factory=dict)
    card_lock: threading.Lock = field(default_factory=threading.Lock)   # one card at a time: CPU/RAM bound

    def _get(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def store(self) -> S.Store:
        return self._get("store", self.store_factory or (lambda: S.Store(self.cfg)))

    def index(self):
        def make():
            from ..rag.index import RagIndex

            return RagIndex.load()
        return self._get("index", self.index_factory or make)

    def llm(self):
        def make():
            from ..llm import OllamaClient

            return OllamaClient.for_role()
        return self._get("llm", self.llm_factory or make)

    def audit(self, name: str | None = None):
        from ..observability.audit import AuditLog

        make = self.audit_factory or (lambda n: AuditLog(n))
        return self._get(("audit", name), lambda: make(name))


# ----------------------------------------------------------------------------- request models


class RetrieveIn(BaseModel):
    query: str = Field(min_length=3, max_length=5000)
    as_of: str | None = None
    exclude_event_id: str | None = None
    collections: list[Literal["uae_precedents", "us_precedents", "regulation"]] | None = None
    k: int = Field(8, ge=1, le=50)


class ClaimIn(BaseModel):
    text: str
    citations: list[str] = []
    quote: str | None = None
    quotes: dict[str, str] = {}
    model_ref: str | None = None
    articles: list[str] = []


class GateIn(BaseModel):
    claims: list[ClaimIn] = Field(min_length=1, max_length=200)
    as_of: str | None = None
    exclude_event_id: str | None = None


class CardIn(BaseModel):
    event_id: str | None = None
    trigger: str | None = Field(None, max_length=20000)
    as_of: str | None = None
    source_url: str | None = None


class DecisionIn(BaseModel):
    card_record: str = Field(min_length=64, max_length=64, description="the scenario_card audit record hash")
    decision: str
    rationale: str = Field(min_length=10, max_length=5000)
    committee: str = Field(min_length=2, max_length=200, description="committee or role, not personal names")
    card_log: str | None = None


# ----------------------------------------------------------------------------- app


def create_app(services: Services | None = None) -> FastAPI:
    svc = services or Services()
    orbit = int(svc.cfg["api"]["orbit"])
    if orbit not in (1, 2):
        raise RuntimeError(f"orbit {orbit} refused: ScenarioSense runs at orbit 1 or 2 only (never autonomous)")
    app = FastAPI(title="ScenarioSense UAE", version=_VERSION,
                  description=DISCLAIMER + " Numbers on cards come only from fitted models, computed per request.")

    def get() -> Services:
        return svc

    @app.get("/health")
    def health(s: Services = Depends(get)):
        out = {"version": _VERSION, "orbit": orbit, "disclaimer": DISCLAIMER}
        try:
            out["store"] = s.store().summary()
        except Exception as e:  # noqa: BLE001 - health reports, never raises
            out["store"] = {"error": str(e)}
        try:
            from ..rag.index import MANIFEST, out_dir

            out["rag_index_built"] = s.index_factory is not None or (out_dir() / MANIFEST).exists()
        except Exception as e:  # noqa: BLE001
            out["rag_index_built"] = f"error: {e}"
        try:
            from ..config import get_settings

            out["llm_role_configured"] = bool(get_settings().LOCAL_LLM_MODEL) or s.llm_factory is not None
        except Exception:  # noqa: BLE001
            out["llm_role_configured"] = s.llm_factory is not None
        try:
            from ..eval import prereg

            v = prereg.verify()
            out["prereg"] = {"version": v.get("version"), "status": v.get("status"), "lock_matches": v.get("matches")}
        except Exception as e:  # noqa: BLE001
            out["prereg"] = {"error": str(e)}
        v = s.audit(None).verify()
        out["audit"] = {"ok": v.ok, "n_records": v.n_records, "problem": v.problem}
        return out

    @app.get("/events")
    def events(regulator: str | None = None, jurisdiction: str | None = None, since: str | None = None,
               until: str | None = None, q: str | None = Query(None, max_length=200),
               limit: int = Query(50, ge=1), offset: int = Query(0, ge=0), s: Services = Depends(get)):
        try:
            return s.store().events(regulator, jurisdiction, since, until, q, limit, offset)
        except LookupError as e:
            raise HTTPException(503, str(e)) from None

    @app.get("/events/{event_id}")
    def event(event_id: str, s: Services = Depends(get)):
        try:
            ev = s.store().event(event_id)
        except LookupError as e:
            raise HTTPException(503, str(e)) from None
        if ev is None:
            raise HTTPException(404, f"no event {event_id}")
        return ev

    @app.post("/retrieve")
    def retrieve(body: RetrieveIn, s: Services = Depends(get)):
        hits = s.index().search(body.query, k=body.k, as_of=body.as_of, exclude_event_id=body.exclude_event_id,
                                collections=body.collections)
        return {"as_of": body.as_of, "exclude_event_id": body.exclude_event_id,
                "hits": [{k: v for k, v in h.as_dict().items() if k != "text"} | {"text": h.row["text"][:1500]}
                         for h in hits]}

    @app.post("/gate")
    def gate(body: GateIn, s: Services = Depends(get)):
        from ..rag.gate import Claim, EvidenceGate

        g = EvidenceGate(s.index(), body.as_of, body.exclude_event_id)
        return g.run([Claim(c.text, list(c.citations), c.quote, c.model_ref, list(c.articles), dict(c.quotes))
                      for c in body.claims])

    @app.post("/cards")
    def cards(body: CardIn, s: Services = Depends(get)):
        from ..rag.card import ScenarioCardGenerator

        if bool(body.event_id) == bool(body.trigger):
            raise HTTPException(422, "give exactly one of event_id or trigger")
        if body.event_id:
            got = s.store().trigger_text(body.event_id)
            if got is None:
                raise HTTPException(404, f"no event {body.event_id}")
            ev, text = got
            event_id, source_url = body.event_id, ev["source_url"]
            as_of = body.as_of or _day_after(ev)
        else:
            if not body.as_of:
                raise HTTPException(422, "a free-text trigger needs as_of (the card date)")
            event_id, text, source_url, as_of = "ADHOC", body.trigger, body.source_url or "", body.as_of
        if not s.card_lock.acquire(blocking=False):
            raise HTTPException(429, "a card is already being generated; retry when it finishes")
        try:
            gen = ScenarioCardGenerator(s.llm(), s.index(), audit=s.audit(None))
            card, call = gen.assess(event_id, text, as_of=as_of, source_url=source_url)
        finally:
            s.card_lock.release()
        return {"disclaimer": DISCLAIMER, "card": card.to_dict(), "markdown": card.to_markdown(),
                "call": {"model": call.model, "latency_s": call.latency_s, "error": call.error}}

    @app.get("/audit/{log}/verify")
    def audit_verify(log: str, s: Services = Depends(get)):
        return _log(s, log).verify().as_dict()

    @app.get("/audit/{log}/trace/{subject}")
    def audit_trace(log: str, subject: str, s: Services = Depends(get)):
        return [_brief(r) for r in _log(s, log).trace(subject)]

    @app.get("/audit/{log}/lineage/{record}")
    def audit_lineage(log: str, record: str, s: Services = Depends(get)):
        from ..observability.audit import AuditError

        try:
            return _log(s, log).lineage(record)
        except AuditError as e:
            raise HTTPException(404, str(e)) from None

    @app.post("/committee/decisions")
    def decide(body: DecisionIn, s: Services = Depends(get)):
        c = svc.cfg["committee"]
        if body.decision not in c["decisions"]:
            raise HTTPException(422, f"decision must be one of {c['decisions']}")
        card_log = _log(s, body.card_log)
        card = next((r for r in card_log.records() if r["hash"] == body.card_record), None)
        if card is None or card["kind"] != "scenario_card":
            raise HTTPException(404, "card_record is not a scenario_card record in the audit log")
        rec = _log(s, c["audit_log"]).append(
            "committee_decision", {"card_record": body.card_record, "card_log": card_log.name,
                                   "decision": body.decision, "rationale": body.rationale,
                                   "committee": body.committee, "decided_by": "human committee"},
            layer="S6", actor=f"committee:{body.committee}", subject=card["subject"])
        return {"recorded": _brief(rec), "note": "recorded as the committee's decision; the system made no decision"}

    @app.get("/committee/decisions")
    def decisions(card_record: str, s: Services = Depends(get)):
        return [r for r in _log(s, svc.cfg["committee"]["audit_log"]).records()
                if r["payload"].get("card_record") == card_record]

    return app


def _log(s: Services, name: str | None):
    from ..observability.audit import AuditError

    try:
        return s.audit(name)
    except AuditError as e:
        raise HTTPException(422, str(e)) from None


def _brief(r: dict) -> dict:
    return {k: r[k] for k in ("seq", "ts", "layer", "kind", "actor", "subject", "hash", "refs")}


def _day_after(ev: dict) -> str:
    import pandas as pd

    d = pd.Timestamp(ev["action_date"])
    if ev.get("date_precision") == "month":
        d += pd.offsets.MonthEnd(0)
    return str((d + pd.Timedelta(days=1)).date())
