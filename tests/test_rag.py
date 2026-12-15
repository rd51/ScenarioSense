"""S3 retrieval + evidence gate on a small hand-written fixture corpus and a bag-of-words embedder (no model)."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from scenariosense.rag import corpus as C
from scenariosense.rag import gate as G
from scenariosense.rag import index as I


def bow_embed(texts):
    """Deterministic stand-in for MiniLM: hashed bag of words, L2-normalised."""
    out = np.zeros((len(texts), 64), np.float32)
    for i, t in enumerate(texts):
        for w in str(t).lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def chunk(cid, coll, text, event=None, date=None, prec="day", url=None, reg="DFSA", art=None):
    d = pd.Timestamp(date) if date else pd.NaT
    return {"chunk_id": cid, "collection": coll, "source_kind": "decision_document", "event_id": event,
            "regulator": reg, "jurisdiction": "UAE", "action_date": d,
            "date_hi": (d + pd.offsets.MonthEnd(0)) if (date and prec == "month") else d, "date_precision": prec,
            "entity": None, "title": text[:40], "text": text, "char_start": 0, "char_end": len(text),
            "source_url": url or f"https://example.org/{cid}", "doc_sha256": "x", "article_id": art, "amount_usd": None}


@pytest.fixture
def chunks():
    return pd.DataFrame([
        chunk("E1#0", "uae_precedents", "bank failed to monitor wire transfers anti money laundering controls",
              "E1", "2021-03-10", url="https://example.org/doc1"),
        chunk("E1#1", "uae_precedents", "the penalty imposed was USD 2,500,000 for the failures", "E1", "2021-03-10",
              url="https://example.org/doc1"),
        chunk("E1#2", "uae_precedents", "senior management oversight of monitoring was weak", "E1", "2021-03-10",
              url="https://example.org/doc1"),
        chunk("E2#0", "uae_precedents", "same notice also names the parent for wire transfer monitoring", "E2",
              "2021-03-12", url="https://example.org/doc1"),
        chunk("E3#0", "uae_precedents", "cyber incident outage payment system failure", "E3", "2022-06-01",
              prec="month"),
        chunk("E4#0", "us_precedents", "teller embezzled customer cash internal fraud", "E4", "2019-01-05", reg="OCC"),
        chunk("E5#0", "us_precedents", "undated enforcement action on wire transfers", "E5", None, reg="SEC"),
        chunk("C1-2026-art8", "regulation", "CBUAE C 1/2026 Article 8 - Master System of Record 8.9 stored in UAE",
              reg="CBUAE", art="8"),
    ])


@pytest.fixture
def idx(chunks):
    cfg = C.load_config()
    cfg["retrieval"].update(k=5, max_chunks_per_event=2)
    cfg["retrieval"]["lexical"]["min_df"] = 1
    return I.RagIndex(chunks, bow_embed(chunks["text"].tolist()), bow_embed, cfg)


# ----------------------------------------------------------------------------- corpus


def test_chunk_offsets_point_at_the_text_and_windows_overlap():
    text = " ".join(f"w{i}" for i in range(50))
    ch = C.chunk_words(text, words=20, overlap=5, min_words=3)
    assert all(text[a:b] == t for a, b, t in ch)
    assert ch[0][2].split()[-5:] == ch[1][2].split()[:5]
    assert ch[-1][2].split()[-1] == "w49"


def test_month_precision_counts_as_the_last_day_of_the_month():
    hi = C.date_hi(pd.Series(["2022-06-01", "2022-06-01"]), pd.Series(["month", "day"]))
    assert list(hi) == [pd.Timestamp("2022-06-30"), pd.Timestamp("2022-06-01")]


def test_corpus_uses_the_document_when_it_has_text_and_the_description_otherwise():
    ev = pd.DataFrame([
        {"event_id": "DFSA-1", "regulator": "DFSA", "jurisdiction": "UAE-DIFC", "is_enforcement": True,
         "action_date": "2020-01-01", "date_precision": "day", "entity": "A", "description": "Fine on A",
         "source_url": "https://d/1", "source_sha256": "s1", "amount_usd": 1.0},
        {"event_id": "VARA-1", "regulator": "VARA", "jurisdiction": "UAE-Dubai", "is_enforcement": True,
         "action_date": "2024-01-01", "date_precision": "day", "entity": "B", "description": "Unlicensed VASP B",
         "source_url": "https://v/1", "source_sha256": "s2", "amount_usd": None},
        {"event_id": "OCC-1", "regulator": "OCC", "jurisdiction": "US", "is_enforcement": True,
         "action_date": "2019-01-01", "date_precision": "day", "entity": "C", "description": "Cease and desist",
         "source_url": "https://o/1", "source_sha256": "s3", "amount_usd": None}])
    docs = pd.DataFrame([{"source_url": "https://d/1", "text": "decision " * 300, "sha256": "dochash"}])
    df, info = C.build_corpus(ev, docs, C.load_config())
    u = df[df.collection == "uae_precedents"]
    assert set(u.loc[u.event_id == "DFSA-1", "source_kind"]) == {"decision_document"}
    assert set(u.loc[u.event_id == "VARA-1", "source_kind"]) == {"event_description"}
    assert (df.loc[df.collection == "us_precedents", "event_id"] == "OCC-1").all()
    reg = df[df.collection == "regulation"]
    assert len(reg) == 20 and reg["source_url"].str.startswith("https://rulebook.centralbank.ae").all()
    assert df["source_url"].ne("").all() and info["uae_events"] == 2


# ----------------------------------------------------------------------------- guard + search


def test_guard_is_strict_on_dates_and_removes_the_event_and_its_document(chunks):
    ok = I.admissible(chunks, as_of="2021-03-10")
    ids = set(chunks.chunk_id[ok])
    assert "E1#0" not in ids                          # same day = not before
    assert "E4#0" in ids and "C1-2026-art8" in ids    # older precedent, regulation always
    assert "E5#0" not in ids                          # undated precedent is never admissible with as_of
    ok = I.admissible(chunks, as_of="2022-06-30")
    assert "E3#0" not in set(chunks.chunk_id[ok])     # June 2022 (month) may be the 30th
    ok = I.admissible(chunks, as_of="2022-07-01")
    assert "E3#0" in set(chunks.chunk_id[ok])
    ok = I.admissible(chunks, exclude_event_id="E2")
    ids = set(chunks.chunk_id[ok])
    assert not ids & {"E2#0", "E1#0", "E1#1", "E1#2"}  # E2 and everything from its document
    assert "C1-2026-art8" in ids


def test_search_never_returns_an_inadmissible_chunk(idx, chunks):
    for q in ["wire transfers monitoring", "penalty", "outage", "Master System of Record 8.9", "fraud cash"]:
        for as_of in [None, "2020-01-01", "2021-03-11", "2023-01-01"]:
            for ex in [None, "E1", "E3"]:
                ok = set(chunks.chunk_id[I.admissible(chunks, as_of, ex)])
                assert {h.chunk_id for h in idx.search(q, as_of=as_of, exclude_event_id=ex)} <= ok


def test_search_caps_chunks_per_event_and_finds_article_numbers_lexically(idx):
    hits = idx.search("monitoring wire transfers penalty management", k=5)
    per = pd.Series([h.row["event_id"] for h in hits if h.row["event_id"]]).value_counts()
    assert per.max() <= 2
    top = idx.search("8.9 Master System of Record", k=3)
    assert top[0].chunk_id == "C1-2026-art8" and top[0].lexical_rank == 1


def test_index_round_trip_checks_hashes(idx, tmp_path):
    d = idx.save(tmp_path / "rag")
    back = I.RagIndex.load(embed=bow_embed, cfg=idx.cfg, d=d)
    assert [h.chunk_id for h in back.search("outage")] == [h.chunk_id for h in idx.search("outage")]
    np.save(d / I.DENSE, idx.dense * 0)
    with pytest.raises(ValueError, match="hash"):
        I.RagIndex.load(embed=bow_embed, cfg=idx.cfg, d=d)


# ----------------------------------------------------------------------------- evidence gate


@pytest.fixture
def gate(idx):
    return G.EvidenceGate(idx, as_of="2023-01-01", exclude_event_id="E9",
                          model_outputs={"DL-2:run1:q90": [12_400_000.0]})


def test_a_quoted_sourced_claim_passes(gate):
    r = gate.check(G.Claim("A precedent penalty was USD 2,500,000 for monitoring failures", ["E1#1"],
                           quote="the penalty imposed was USD 2,500,000"))
    assert r.passed and r.reasons == [] and 0 < r.support_overlap <= 1


@pytest.mark.parametrize("claim, reason", [
    (G.Claim("Controls were weak"), "no_source"),
    (G.Claim("Controls were weak", ["NOPE#0"], quote="weak"), "unknown_chunk"),
    (G.Claim("Controls were weak", ["E1#2"]), "cited_claim_without_quote"),
    (G.Claim("Controls were weak", ["E1#2"], quote="controls were catastrophically weak"), "quote_not_in_cited_source"),
    (G.Claim("Oversight was weak in 3 units", ["E1#2"], quote="oversight of monitoring was weak"), "unsourced_number"),
    (G.Claim("Tail loss could reach USD 40 million", model_ref="DL-2:run1:q90"), "unsourced_number"),
    (G.Claim("Maps to Art. 25", ["C1-2026-art8"], quote="Master System of Record"), "unverified_article"),
    (G.Claim("x", model_ref="DL-9:none"), "unknown_model_output"),
])
def test_the_gate_rejects_untraceable_claims(gate, claim, reason):
    r = gate.check(claim)
    assert not r.passed and any(x.startswith(reason) for x in r.reasons), r.reasons


def test_the_gate_rejects_sources_dated_after_the_card_and_the_assessed_event(idx):
    early = G.EvidenceGate(idx, as_of="2020-06-01")
    r = early.check(G.Claim("Outage precedent", ["E3#0"], quote="payment system failure"))
    assert not r.passed and r.reasons[0].startswith("inadmissible_source")
    own = G.EvidenceGate(idx, as_of="2023-01-01", exclude_event_id="E1")
    assert not own.check(G.Claim("Monitoring failed", ["E1#0"], quote="failed to monitor")).passed


def test_numbers_come_from_quotes_or_fitted_models_only(gate):
    ok = gate.check(G.Claim("The 90% band upper end is USD 12.4 million", model_ref="DL-2:run1:q90"))
    assert not ok.passed and ok.reasons == ["unsourced_number(90)"]       # "90%" is a number too - must be sourced
    ok = gate.check(G.Claim("Upper end of the band: USD 12.4 million", model_ref="DL-2:run1:q90"))
    assert ok.passed
    assert gate.check(G.Claim("Maps to Art. 8.9 (Master System of Record)", ["C1-2026-art8"],
                              quote="Master System of Record 8.9")).passed


def test_numbers_in_parses_scales_and_ignores_article_references():
    assert G.numbers_in("USD 2.5 million and 40% under Art. 8.9, Article 15.2.1") == [2.5e6, 40.0]
    assert G.numbers_in("AED 1,000,000") == [1e6]


def test_evidence_share_counts_failures_and_keeps_them(gate):
    res = gate.run([G.Claim("Controls were weak"),
                    G.Claim("Penalty USD 2,500,000", ["E1#1"], quote="USD 2,500,000")])
    assert res["n_claims"] == 2 and res["n_passed"] == 1 and res["evidence_share"] == 0.5
    assert res["claims"][0]["reasons"] == ["no_source"]
