"""S3 scenario card: retrieve -> generate (scripted LLM) -> gate. Hand-written fixture corpus, no model, no network."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from scenariosense.llm import ScriptedLLM
from scenariosense.rag import card as K
from scenariosense.rag import corpus as C
from scenariosense.rag import index as I
from test_rag import bow_embed, chunk

TRIGGER_TEXT = ("A UAE exchange house failed to file suspicious transaction reports on 14 customers and its "
                "compliance officer did not escalate alerts. The regulator imposed a penalty.")


@pytest.fixture
def idx():
    rows = pd.DataFrame([
        chunk("P1#0", "uae_precedents", "the firm failed to monitor transactions and did not report suspicious "
              "transactions to the FIU on time", "P1", "2020-05-01", url="https://example.org/p1"),
        chunk("P2#0", "uae_precedents", "senior management did not oversee the compliance function", "P2",
              "2021-02-01", url="https://example.org/p2"),
        chunk("LATE#0", "uae_precedents", "suspicious transactions were not reported by the exchange house", "LATE",
              "2025-01-01", url="https://example.org/late"),
        chunk("SELF#0", "uae_precedents", "exchange house failed to file suspicious transaction reports", "EV1",
              "2023-03-01", url="https://example.org/self"),
        chunk("US1#0", "us_precedents", "bank failed to file suspicious activity reports BSA", "US1", "2018-01-01",
              reg="FinCEN"),
        chunk("C1-2026-art7", "regulation", "CBUAE C 1/2026 Article 7 - Internal Control System.", reg="CBUAE",
              art="7"),
        chunk("C1-2026-art5", "regulation", "CBUAE C 1/2026 Article 5 - Role of Senior Management.", reg="CBUAE",
              art="5"),
    ])
    cfg = C.load_config()
    cfg["retrieval"]["lexical"]["min_df"] = 1
    return I.RagIndex(rows, bow_embed(rows["text"].tolist()), bow_embed, cfg)


def reply(**over) -> str:
    r = {
        "event_type": {"code": "CPBP", "evidence": [{"source": "TRIGGER",
                                                     "quote": "failed to file suspicious transaction reports"}]},
        "failure_paths": [{"code": "FP03", "statement": "STRs on 14 customers were not filed",
                           "evidence": [{"source": "TRIGGER", "quote": "suspicious transaction reports on 14 customers"},
                                        {"source": "P1#0", "quote": "did not report suspicious transactions"}]}],
        "control_gaps": [{"statement": "alerts were not escalated by compliance",
                          "evidence": [{"source": "TRIGGER", "quote": "compliance officer did not escalate alerts"}]}],
        "articles": [{"article": "7", "statement": "internal controls failed",
                      "evidence": [{"source": "C1-2026-art7", "quote": "Internal Control System"}]}],
        "assumptions": ["the exchange house is a licensed financial institution"],
    }
    r.update(over)
    return json.dumps(r)


def gen(idx, text, **kw):
    llm = ScriptedLLM(lambda m, s: text)
    return K.ScenarioCardGenerator(llm, idx, **kw), llm


def test_a_grounded_reply_becomes_a_card_with_no_llm_numbers(idx):
    g, llm = gen(idx, reply())
    card, call = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01", source_url="https://example.org/self")
    assert card.problems == [] and card.unsupported == []
    assert card.event_type == "CPBP" and "LLM proposal" in card.event_type_source
    assert [f["code"] for f in card.failure_paths] == ["FP03"] and card.articles[0]["article"] == "7"
    assert card.evidence_share == 1.0 and card.n_items == 5
    assert card.severity_band_usd is None and card.risk_rating is None and "not built" in card.severity_status
    assert card.view().band_mid is None and card.view().articles == frozenset({"7"})
    assert "severity_band_usd" not in K.CARD_SCHEMA["properties"] and "risk_rating" not in K.CARD_SCHEMA["properties"]


def test_the_prompt_only_offers_admissible_sources(idx):
    g, llm = gen(idx, reply())
    card, _ = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01", source_url="https://example.org/self")
    offered = set(card.provenance["sources_offered"])
    assert {"P1#0", "P2#0", "US1#0", "C1-2026-art7", "C1-2026-art5"} <= offered
    assert not offered & {"LATE#0", "SELF#0"}            # after the card date / the assessed event itself
    prompt = llm.seen[0][-1]["content"]
    assert "[LATE#0]" not in prompt and "[SELF#0]" not in prompt and "[P1#0]" in prompt


@pytest.mark.parametrize("over, reason", [
    ({"failure_paths": [{"code": "FP03", "statement": "STRs were not filed",
                         "evidence": [{"source": "P1#0", "quote": "the bank laundered billions"}]}]},
     "quote_not_in_cited_source"),
    ({"failure_paths": [{"code": "FP42", "statement": "STRs were not filed",
                         "evidence": [{"source": "P1#0", "quote": "did not report suspicious transactions"}]}]},
     "unknown_failure_path_code"),
    ({"failure_paths": [{"code": "FP03", "statement": "STRs on 30 customers were not filed",
                         "evidence": [{"source": "P1#0", "quote": "did not report suspicious transactions"}]}]},
     "unsourced_number"),
    ({"failure_paths": [{"code": "FP03", "statement": "exchange houses do not report",
                         "evidence": [{"source": "LATE#0", "quote": "suspicious transactions were not reported"}]}]},
     "inadmissible_source"),
    ({"articles": [{"article": "25", "statement": "x", "evidence": [{"source": "C1-2026-art7",
                                                                      "quote": "Internal Control System"}]}]},
     "unverified_article"),
    ({"assumptions": ["about 40% of alerts were ignored"]}, "number_in_assumption"),
    ({"control_gaps": [{"statement": "weak oversight", "evidence": []}]}, "no_source"),
])
def test_untraceable_items_are_kept_as_unsupported_with_reasons(idx, over, reason):
    g, _ = gen(idx, reply(**over))
    card, _ = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01")
    assert any(any(r.startswith(reason) for r in u["reasons"]) for u in card.unsupported), card.unsupported
    assert card.evidence_share < 1.0


def test_dl1_supplies_the_event_type_when_given(idx):
    g, _ = gen(idx, reply(), dl1_predict=lambda t: ("EF", {"EF": 0.7, "CPBP": 0.3}), dl1_ref="run-x")
    card, _ = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01")
    assert card.event_type == "EF" and card.event_type_source == "DL-1 run-x"
    assert card.provenance["llm_event_type_proposal"] == "CPBP"


def test_an_unusable_reply_gives_an_empty_card_with_the_problem(idx):
    g, _ = gen(idx, "not json at all")
    card, _ = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01")
    assert card.problems == ["unparseable reply"] and card.failure_paths == [] and card.evidence_share is None


def test_markdown_states_the_limits(idx, tmp_path):
    g, _ = gen(idx, reply(assumptions=["about 40% of alerts were ignored"]))
    card, call = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01")
    md = card.to_markdown()
    assert "A human risk committee decides" in md and "not available" in md and "number_in_assumption" in md
    out = K.save_card(card, call, tmp_path)
    saved = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert saved["card"]["event_id"] == "EV1" and saved["call"]["call_tag"] == "scenario_card"


def test_cards_say_whether_the_event_is_after_the_models_cutoff(monkeypatch):
    import datetime as dt

    import scenariosense.llm_registry as R

    class E:
        cutoff_date = dt.date(2023, 12, 31)

    monkeypatch.setattr(R, "load_registry", lambda: {"m": E()})
    assert K.cutoff_status("m", "2024-02-01")["post_cutoff"] is True
    pre = K.cutoff_status("m", "2023-03-01")
    assert pre["post_cutoff"] is False and "PRE-cutoff" in pre["note"]
    assert K.cutoff_status("other", "2024-02-01")["post_cutoff"] is None
