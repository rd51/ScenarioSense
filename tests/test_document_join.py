"""Joining decision documents into events, and refreshing the gold queue without touching annotations."""

import pandas as pd
import pytest

from scenariosense import paths
from scenariosense.data import documents as dmod
from scenariosense.data import pipeline
from scenariosense.data.normalise import _join_documents

LISTING = "https://www.centralbank.ae/en/our-operations/enforcement/"


def _ev(**over):
    base = dict(regulator="DFSA", description="x", action_date=pd.Timestamp("2020-01-01"), source_url="u",
                source_url_kind="document", source_url_flag=None, quality_flags=None, amount=None, amount_usd=None,
                currency=None, amount_source=None, amount_kind=None, amount_is_aggregate=False, n_entities=1,
                action_type="decision_notice")
    return {**base, **over}


def _doc(**over):
    base = dict(regulator="DFSA", date="Jan 2020", title="x", category="Decision Notice", source_url="u",
                downloaded=True, n_chars=5000, text_method="text_layer", amount=None, currency=None, rule=None,
                review_flags="")
    return {**base, **over}


@pytest.fixture
def docs(tmp_path, monkeypatch):
    f = tmp_path / "uae_documents.parquet"
    monkeypatch.setattr(dmod, "OUT", f)
    return lambda rows: pd.DataFrame(rows).to_parquet(f, index=False)


def test_amount_from_document_fills_an_empty_row(docs):
    docs([_doc(amount=109200.0, currency="USD", rule="impose_penalty")])
    ev, st = _join_documents(pd.DataFrame([_ev()]))
    r = ev.iloc[0]
    assert (r.amount, r.currency, r.amount_source, r.amount_kind) == (109200.0, "USD", "document", "penalty")
    assert "document_text_available(text_layer)" in r.quality_flags and st["amounts_added_from_documents"] == 1


@pytest.mark.parametrize("flag", ["suspended_penalty", "appeal_or_review_decision", "per_entity_amount"])
def test_flagged_amounts_are_not_carried(docs, flag):
    docs([_doc(amount=30000.0, currency="USD", review_flags=flag)])
    r = _join_documents(pd.DataFrame([_ev()]))[0].iloc[0]
    assert pd.isna(r.amount) and f"document_amount_not_carried(30000 USD: {flag})" in r.quality_flags


def test_one_document_shared_by_two_rows_is_counted_once(docs):
    docs([_doc(amount=56000.0, currency="USD")])
    ev = pd.DataFrame([_ev(action_type="enforceable_undertaking"), _ev(action_type="decision_notice")])
    out = _join_documents(ev)[0]
    assert out.amount.notna().sum() == 1
    assert out.loc[out.action_type == "decision_notice", "amount"].iloc[0] == 56000.0


def test_cbuae_row_gets_its_own_press_release_and_title_amount_is_checked(docs):
    docs([_doc(regulator="CBUAE", title="CBUAE Imposes AED 2 million", date="24 June 2025", category="Press Release",
               source_url="https://centralbank.ae/media/a/pr.pdf", amount=2e6, currency="AED"),
          _doc(regulator="CBUAE", title="CBUAE Imposes a Sanction", date="21 July 2025", category="Press Release",
               source_url="https://centralbank.ae/media/b/pr2.pdf", amount=8e5, currency="AED")])
    ev = pd.DataFrame([
        _ev(regulator="CBUAE", description="CBUAE Imposes AED 2 million", action_date=pd.Timestamp("2025-06-24"),
            source_url=LISTING, source_url_kind="listing_page", source_url_flag="unverified_pdf_link",
            amount=2e6, currency="AED", amount_source="title", amount_kind="penalty"),
        _ev(regulator="CBUAE", description="CBUAE Imposes a Sanction", action_date=pd.Timestamp("2025-07-21"),
            source_url=LISTING, source_url_kind="listing_page")])
    out, st = _join_documents(ev)
    assert list(out.source_url) == ["https://centralbank.ae/media/a/pr.pdf", "https://centralbank.ae/media/b/pr2.pdf"]
    assert out.source_url_flag.isna().all() and set(out.source_url_kind) == {"press_release"}
    assert "amount_confirmed_by_document" in out.quality_flags[0] and out.amount_source[0] == "title"
    assert out.amount[1] == 8e5 and round(out.amount_usd[1], 2) == round(8e5 / 3.6725, 2)
    assert st["cbuae_urls_verified"] == 2 and st["title_amounts_confirmed"] == 1


def test_no_documents_table_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(dmod, "OUT", tmp_path / "absent.parquet")
    ev = pd.DataFrame([_ev()])
    out, st = _join_documents(ev)
    assert out.equals(ev) and st == {"documents_table": "absent"}


# ----------------------------------------------------------------------------- gold queue

def test_queue_refresh_never_touches_annotations(tmp_path, monkeypatch):
    q = tmp_path / "queue.csv"
    monkeypatch.setattr(paths, "UAE_GOLD_QUEUE", q)
    monkeypatch.setattr(paths, "ANNOTATION_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "_text_files", lambda: {"https://d/1.pdf": "data/processed/document_text/DFSA/1.txt"})
    old = pd.DataFrame([{c: "" for c in pipeline.QUEUE_COLUMNS if c != "document_text_file"}])
    old.loc[0, ["event_id", "regulator", "description", "source_url"]] = ["DFSA-1", "DFSA", "old text", "https://d/1.pdf"]
    old.loc[0, ["a1_basel_L1", "a1_notes", "adjudicator"]] = ["CPBP", "read the notice", "RD"]
    old["team_extra"] = "keep me"
    old.to_csv(q, index=False)
    ev = pd.DataFrame([
        {"event_id": "DFSA-1", "regulator": "DFSA", "is_enforcement": True, "action_date": "2020-01-01",
         "entity": "X", "action_type": "decision_notice", "description": "new text", "source_url": "https://d/1.pdf",
         "source_url_kind": "document"},
        {"event_id": "DFSA-2", "regulator": "DFSA", "is_enforcement": True, "action_date": "2021-01-01",
         "entity": "Y", "action_type": "censure", "description": "d2", "source_url": "https://d/2.pdf",
         "source_url_kind": "document"},
        {"event_id": "FRB-1", "regulator": "FRB", "is_enforcement": True, "action_date": "2021-01-01",
         "entity": "Z", "action_type": "x", "description": "us", "source_url": "https://f", "source_url_kind": "document"}])
    st = pipeline.write_annotation_queue(ev)
    out = pd.read_csv(q, dtype=str, keep_default_na=False).set_index("event_id")
    assert list(out.index) == ["DFSA-1", "DFSA-2"]                       # UAE only; new event appended
    assert out.loc["DFSA-1", ["a1_basel_L1", "a1_notes", "adjudicator"]].tolist() == ["CPBP", "read the notice", "RD"]
    assert out.loc["DFSA-1", "description"] == "new text"                # reference column refreshed
    assert out.loc["DFSA-1", "document_text_file"].endswith("1.txt") and out.loc["DFSA-2", "document_text_file"] == ""
    assert out.loc["DFSA-1", "team_extra"] == "keep me"
    assert st == {"existing": 1, "appended": 1, "refreshed": 1, "orphaned(no longer in events)": 0}
    assert pipeline.write_annotation_queue(ev)["refreshed"] == 0          # idempotent


def test_queue_never_shows_weak_labels():
    assert not any("basel_L1_label" in c or "weak" in c for c in pipeline.QUEUE_COLUMNS)
