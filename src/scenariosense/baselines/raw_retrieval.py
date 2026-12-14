"""LLM + raw retrieval, no evidence gate: the H5 / H6a comparator (prereg H5 comparators, H6a "LLM without evidence
gate").

It is the single-LLM card plus the sources the S3 scenario card is offered:
  - same model, options, output schema and parser as `single_llm.SingleLLMCard`, so the two LLM comparators differ
    only by retrieval;
  - same retrieval code (`rag.card.retrieve`), settings (config/card.yaml `retrieval`) and time guard as the S3 card
    (precedents dated before the card date; the assessed event and its document excluded), so it differs from
    ScenarioSense by the evidence gate (and, once S4 exists, the agent debate).

Nothing is gated. Every item the LLM returns counts, and its severity band and risk rating are the LLM's own - that
is the comparator being measured, labelled `kind = "baseline_llm_raw_retrieval"`, never shown as a ScenarioSense card
(CLAUDE.md §2.5). The only check besides parsing is a citation DIAGNOSTIC for the traceability annotators: which
claim sources were among the ids offered. It removes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..eval import harness as H
from ..gcc.profile import load_profile
from ..llm import LLMCall, LLMClient
from ..prompts import load_prompt
from ..rag import card as K
from ..repro import sha256_file
from . import config_sha256, load_config
from .single_llm import CARD_SCHEMA, BaselineCard, parse_card

KIND = "baseline_llm_raw_retrieval"
NUMBERS_FROM = "LLM, ungrounded; retrieved sources offered, no evidence gate (comparator only)"


def card_date(action_date, date_precision: str | None = None) -> str:
    """The day after the action is public (month-precision dates: after the month ends) - the S3 card's default."""
    hi = pd.Timestamp(action_date) + (pd.offsets.MonthEnd(0) if date_precision == "month" else pd.Timedelta(0))
    return str((hi + pd.Timedelta(days=1)).date())


def citation_diagnostic(card: BaselineCard, offered: list[str]) -> dict:
    ok = set(offered) | {K.TRIGGER}
    srcs = [c["source"].strip().strip("[]") for c in card.claims]
    cited = [s for s in srcs if s.lower() != "none"]
    return {"n_claims": len(srcs), "n_cited": len(cited),
            "cited_offered": sum(s in ok for s in cited),
            "cited_not_offered": sorted({s for s in cited if s not in ok}),
            "note": "diagnostic for the traceability annotators; nothing was removed"}


@dataclass
class RawRetrievalRun:
    cards: list[BaselineCard]
    calls: list[LLMCall]
    sources: dict[str, list[dict]]          # event_id -> the sources offered (chunk_id, collection, url, date, score)
    prompt: str
    prompt_sha256: str
    config_sha256: str
    retrieval_config_sha256: str
    seed: int


class RawRetrievalCard:
    def __init__(self, client: LLMClient, index):
        self.client, self.index = client, index
        self.cfg = load_config()["raw_retrieval_card"]
        self.rcfg = K.load_config()["retrieval"]
        agent, version = self.cfg["prompt"].split("/")
        self.prompt = load_prompt(agent, version)
        prof = load_profile(self.cfg["jurisdiction"])
        self.articles = prof.regulatory.article_index
        self.jurisdiction = prof.name
        self._index_text = "\n".join(f"- {a.id} - {a.title}" for a in self.articles.articles if a.mappable)

    def assess(self, proto: H.Protocol, df: pd.DataFrame, text_col: str = "text", id_col: str = "event_id",
               seed: int | None = None) -> RawRetrievalRun:
        """One card per row; the card date (retrieval cut-off) is `as_of` if the frame has it, else the day after
        `action_date`. `seed` overrides the config seed for the H6a stability reruns (42-46)."""
        H.check_data(proto, df, llm_involved=True)
        opts = {**self.cfg["options"], **({"seed": seed} if seed is not None else {})}
        cut = self.cfg["max_input_chars"]
        cards, calls, offered = [], [], {}
        for _, row in df.iterrows():
            eid, text = str(row[id_col]), str(row[text_col])
            as_of = row["as_of"] if "as_of" in df.columns and pd.notna(row.get("as_of")) else \
                card_date(row["action_date"], row.get("date_precision"))
            trig = text[:cut]
            src = K.retrieve(self.index, self.rcfg, trig, as_of, eid)
            offered[eid] = [{k: s.get(k) for k in ("chunk_id", "collection", "regulator", "action_date",
                                                   "source_url", "score")} for s in src]
            msgs = self.prompt.render(jurisdiction=self.jurisdiction, instrument=self.articles.instrument or "",
                                      article_index=self._index_text, trigger=trig,
                                      sources=K.sources_text(src, self.rcfg["source_max_chars"]))
            call = self.client.chat(msgs, schema=CARD_SCHEMA, options=opts, call_tag="raw_retrieval_card")
            call.meta.update({"event_id": eid, "as_of": str(as_of), "prompt": self.cfg["prompt"],
                              "prompt_sha256": self.prompt.sha256, "input_truncated": len(text) > cut,
                              "sources_offered": [s["chunk_id"] for s in src]})
            calls.append(call)
            card = parse_card(eid, "" if call.error else call.text, self.articles)
            card.kind, card.numbers_from = KIND, NUMBERS_FROM
            if call.error:
                card.problems.append(f"call failed: {call.error}")
            call.meta["citations"] = citation_diagnostic(card, [s["chunk_id"] for s in src])
            cards.append(card)
        return RawRetrievalRun(cards, calls, offered, self.cfg["prompt"], self.prompt.sha256, config_sha256(),
                               sha256_file(K.CONFIG), opts["seed"])
