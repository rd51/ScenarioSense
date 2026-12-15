"""H5 comparator "LLM + raw retrieval, no evidence gate": scripted LLM, hand-written fixture index, synthetic events."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from scenariosense.baselines import raw_retrieval as R
from scenariosense.baselines.single_llm import SingleLLMCard, stability_views
from scenariosense.eval import harness as H
from scenariosense.eval.metrics import stability
from scenariosense.llm import ScriptedLLM
from scenariosense.rag import card as K
from scenariosense.rag import corpus as C
from scenariosense.rag import index as I
from test_rag import bow_embed, chunk


@pytest.fixture
def idx():
    rows = pd.DataFrame([
        chunk("P1#0", "uae_precedents", "exchange house failed to report suspicious transactions", "P1", "2021-05-01"),
        chunk("SELF#0", "uae_precedents", "exchange house failed to file suspicious transaction reports", "S0",
              "2025-03-01"),
        chunk("LATE#0", "uae_precedents", "exchange house suspicious transactions not reported", "LATE", "2025-09-01"),
        chunk("US1#0", "us_precedents", "bank failed to file suspicious activity reports", "US1", "2018-01-01",
              reg="FinCEN"),
        chunk("C1-2026-art7", "regulation", "CBUAE C 1/2026 Article 7 - Internal Control System.", reg="CBUAE",
              art="7"),
    ])
    cfg = C.load_config()
    cfg["retrieval"]["lexical"]["min_df"] = 1
    return I.RagIndex(rows, bow_embed(rows["text"].tolist()), bow_embed, cfg)


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def _events(n=1, date="2025-03-01"):
    return pd.DataFrame({"event_id": [f"S{i}" for i in range(n)],
                         "text": ["An exchange house failed to file suspicious transaction reports."] * n,
                         "action_date": pd.Timestamp(date), "date_precision": "day", "is_synthetic": True,
                         "regulator": "SYN"})


REPLY = {"event_type": "CPBP", "failure_paths": ["STRs not filed"], "control_gaps": ["no escalation"],
         "articles": ["7", "42"], "severity_band_usd": {"low": 1e5, "high": 1e7}, "risk_rating": 4,
         "assumptions": ["licensed exchange house"],
         "claims": [{"claim": "STRs were not filed", "source": "TRIGGER"},
                    {"claim": "a similar case was fined", "source": "[P1#0]"},
                    {"claim": "made-up precedent", "source": "XYZ#9"},
                    {"claim": "AML fines are common", "source": "none"}]}


def test_same_schema_as_single_llm_plus_time_guarded_sources(idx, proto):
    llm = ScriptedLLM(lambda m, s: json.dumps(REPLY))
    run = R.RawRetrievalCard(llm, idx).assess(proto, _events())
    card, call = run.cards[0], run.calls[0]
    assert card.kind == R.KIND and "no evidence gate" in card.numbers_from
    assert card.articles == ["7"] and card.invalid_articles == ["42"]                 # same parser as single LLM
    assert card.band_mid == pytest.approx(1e6) and card.risk_rating == 4               # LLM numbers kept, labelled
    offered = [s["chunk_id"] for s in run.sources["S0"]]
    assert "P1#0" in offered and "US1#0" in offered and "C1-2026-art7" in offered
    assert "LATE#0" not in offered and "SELF#0" not in offered                         # after card date / own event
    user = llm.seen[0][1]["content"]
    assert "[P1#0] UAE precedent" in user and "[C1-2026-art7] Regulation" in user and "LATE#0" not in user
    assert call.meta["as_of"] == "2025-03-02" and run.prompt == "raw_retrieval_card/v1"
    assert len(run.retrieval_config_sha256) == 64 and run.seed == 42


def test_nothing_is_gated_and_citations_are_only_diagnosed(idx, proto):
    run = R.RawRetrievalCard(ScriptedLLM(lambda m, s: json.dumps(REPLY)), idx).assess(proto, _events())
    card, d = run.cards[0], run.calls[0].meta["citations"]
    assert len(card.claims) == 4 and card.failure_paths == ["STRs not filed"]          # nothing removed
    assert d == {"n_claims": 4, "n_cited": 3, "cited_offered": 2, "cited_not_offered": ["XYZ#9"],
                 "note": "diagnostic for the traceability annotators; nothing was removed"}


def test_differs_from_single_llm_only_by_the_sources(idx, proto):
    a, b = ScriptedLLM(lambda m, s: json.dumps(REPLY)), ScriptedLLM(lambda m, s: json.dumps(REPLY))
    SingleLLMCard(a).assess(proto, _events())
    R.RawRetrievalCard(b, idx).assess(proto, _events())
    assert a.seen[0][0] == b.seen[0][0]                                                # same system message
    assert "Retrieved sources" in b.seen[0][1]["content"] and "Retrieved sources" not in a.seen[0][1]["content"]


def test_shares_the_s3_cards_retrieval(idx):
    g = K.ScenarioCardGenerator(ScriptedLLM(lambda m, s: "{}"), idx)
    trig = _events()["text"][0]
    assert ([s["chunk_id"] for s in g.sources(trig, "2025-03-02", "S0")] ==
            [s["chunk_id"] for s in K.retrieve(idx, K.load_config()["retrieval"], trig, "2025-03-02", "S0")])


def test_guards_reruns_and_failures(idx, proto):
    with pytest.raises(H.ProtocolError):
        R.RawRetrievalCard(ScriptedLLM(lambda m, s: "{}"), idx).assess(proto, _events(date="2020-01-01"))
    runs = [R.RawRetrievalCard(ScriptedLLM(lambda m, s, r=r: json.dumps({**REPLY, "risk_rating": r})), idx)
            .assess(proto, _events(2), seed=sd) for sd, r in ((42, 4), (43, 4), (44, 2))]
    assert [r.calls[0].options["seed"] for r in runs] == [42, 43, 44]
    assert stability(stability_views(runs)[0]) == pytest.approx(1 - (0.25 * 0.5) * 2 / 3)
    bad = R.RawRetrievalCard(ScriptedLLM(lambda m, s: None), idx).assess(proto, _events())
    assert bad.cards[0].band_mid is None and any("call failed" in p for p in bad.cards[0].problems)
    assert R.card_date("2025-03-10", "month") == "2025-04-01"
