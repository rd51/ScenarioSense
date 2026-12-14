"""UAE decision-document pass: amount rules, CBUAE re-index, fetch cache, pilot guard (no network)."""

import json

import pandas as pd
import pytest

from scenariosense.data import documents as d


@pytest.mark.parametrize("text,amount,cur,pre,rule", [
    ("the DFSA has decided to impose on VWL a financial penalty of USD 109,200 (the Fine). Were it not for the "
     "discount, the DFSA would have imposed a fine of USD 156,000. the fine figure after Step 2 is USD 130,000.",
     109200, "USD", 156000, "impose_penalty"),
    ("The CBUAE has imposed a financial sanction of AED 10 million on Omda Exchange.", 10e6, "AED", None,
     "imposes_penalty"),
    ("(2) a fine of US$150,000 pursuant to Article 90(2)(a) of the Regulatory Law.", 150000, "USD", None, "penalty_of"),
    ("decided to impose on Vedas a fine of USD100,000 (the Fine)", 100000, "USD", None, "impose_penalty"),
    ("the firm agreed to pay the DFSA a sum of USD 1,200,000.", 1.2e6, "USD", None, "agreed_to_pay"),
    ("X undertakes to pay a sum of USD$5,000 to the DFSA within 30 days", 5000, "USD", None, "undertakes_to_pay"),
])
def test_operative_amount(text, amount, cur, pre, rule):
    r = d.extract_amount(text)
    assert (r["amount"], r["currency"], r["pre_discount_amount"], r["rule"]) == (amount, cur, pre, rule)
    assert r["evidence"]  # every amount keeps the sentence it came from


@pytest.mark.parametrize("text", [
    "The DFSA withdrew the licence of X Ltd. The IPO offered shares with a nominal value of US$1.00.",
    "an award against the individual in excess of $10,000",           # a definition, not a penalty
    "the fine figure after Step 2 is USD 130,000.",                   # a calculation step, not the operative amount
])
def test_no_amount_without_an_operative_sentence(text):
    assert d.extract_amount(text)["amount"] is None


def test_first_operative_sentence_wins():
    t = ("ACTION: the DFSA has decided to impose a fine of USD 50,000 (the Fine). ... Later, a fine of USD 70,000 "
         "would be appropriate for a firm of its size.")
    assert d.extract_amount(t)["amount"] == 50000


def test_post_hoc_rule_is_not_a_pilot_rule():
    assert "undertakes_to_pay" not in d.PILOT_RULES and {r for r, _ in d._OPERATIVE} > d.PILOT_RULES


CARDS = """
<div class="card scale-card"><p>Press Release</p><h3 class="card-title">CBUAE Imposes a Financial Penalty of AED 5
 Million on a Bank</h3><p> 01 May 2024 </p><a href="/media/x/penalty-a-en.pdf">Download</a></div>
<div class="card scale-card"><p>Press Release</p><h3 class="card-title">Second</h3><p>02 May 2024</p>
 <a href="/media/y/b.pdf">pdf</a><a href="/media/y/b-ar.pdf">ar</a></div>
<div class="card scale-card"><p>To impose sanctions</p><h3 class="card-title">Mandate</h3></div>
"""


def test_cbuae_card_parse_takes_the_link_from_its_own_card():
    df = d.parse_cbuae_page(CARDS, "https://centralbank.ae/en/our-operations/enforcement/")
    assert list(df.title.str[:13]) == ["CBUAE Imposes", "Second"]          # the mandate card is not a press release
    assert df.document_url[0] == "https://centralbank.ae/media/x/penalty-a-en.pdf"
    assert df.date[0] == "01 May 2024"
    assert pd.isna(df.document_url[1]) and df.n_pdf_links_in_card[1] == 2  # ambiguous -> no guess


class _Resp:
    def __init__(self, status, content):
        self.status_code, self.content = status, content


class _Session:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def get(self, url, timeout):
        self.calls.append(url)
        return self.answers[url]


def test_fetch_caches_records_and_rejects_non_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "DOC_DIR", tmp_path)
    s = _Session({"u1": _Resp(200, b"%PDF-1.4 body"), "u2": _Resp(200, b"<html>login</html>"),
                  "u3": _Resp(404, b"")})
    waits = []
    idx = d.fetch("DFSA", ["u1", "u2", "u3", "u1"], session=s, sleep=waits.append)
    assert s.calls == ["u1", "u2", "u3"]                       # duplicates fetched once
    assert set(idx.http_status.astype(str)) == {"200", "200-not-pdf", "404"}
    assert d._doc_path("DFSA", "u1").exists() and not d._doc_path("DFSA", "u2").exists()
    assert len(waits) == 2                                      # polite gap between requests
    s2 = _Session({})
    d.fetch("DFSA", ["u1"], session=s2, sleep=waits.append)
    assert s2.calls == []                                       # cached: no network


def test_text_layer_used_before_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "TEXT_CACHE", tmp_path / "txt")
    monkeypatch.setattr(d, "pdf_text", lambda p: ("x" * 600, 3))
    monkeypatch.setattr(d, "ocr_text", lambda p: pytest.fail("OCR must not run when a text layer exists"))
    assert d.document_text(tmp_path / "a.pdf", "DFSA") == ("x" * 600, 3, "text_layer")


def test_scans_are_ocrd_once_and_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "TEXT_CACHE", tmp_path / "txt")
    monkeypatch.setattr(d, "pdf_text", lambda p: ("", 2))
    calls = []
    monkeypatch.setattr(d, "ocr_text", lambda p: calls.append(p) or "decided to impose a fine of USD 9,000")
    for _ in range(2):
        text, pages, method = d.document_text(tmp_path / "scan.pdf", "DFSA")
    assert (method, pages, len(calls)) == ("ocr", 2, 1)
    assert d.document_text(tmp_path / "scan.pdf", "DFSA", ocr=False)[2] == "text_layer"


def test_pilot_runs_once_and_never_overwrites_its_record(tmp_path, monkeypatch):
    rec = tmp_path / "pilot.json"
    rec.write_text(json.dumps({"amount_yield": 0.3, "go": False, "documents": []}), encoding="utf-8")
    monkeypatch.setattr(d, "PILOT_JSON", rec)
    monkeypatch.setattr(d, "fetch", lambda *a, **k: pytest.fail("a recorded pilot must not re-fetch"))
    out = d.pilot()
    assert out == {"already_run": True, "amount_yield": 0.3, "go": False}
    assert json.loads(rec.read_text(encoding="utf-8"))["amount_yield"] == 0.3


def test_pilot_spec_is_pre_registered():
    spec = d.load_spec()
    assert spec["pilot"]["n_documents"] == 20 and "0.50" in spec["pilot"]["go_rule"]
    assert str(spec["written_on"]) <= "2026-12-14"


@pytest.mark.parametrize("text,amount", [
    ("The Central Bank of the UAE (CBUAE) imposed a financial sanction of 10,700,000 on an exchange house", 10.7e6),
    ("The CBUAE imposed a financial sanction on a bank of 3,000,000, pursuant to Article 14 of the Federal", 3e6),
    ("imposed a financial sanction of amount 100 million on an exchange house, pursuant to Article 14", 100e6),
    ("imposed varying financial sanctions amounting to 4,100,000 on three exchange houses", 4.1e6),
])
def test_cbuae_amount_without_the_dropped_dirham_symbol(text, amount):
    r = d.extract_amount(text, "CBUAE")
    assert (r["amount"], r["currency"], r["rule"]) == (amount, "AED", "cbuae_bare_amount")
    assert d.extract_amount(text, "DFSA")["amount"] is None        # bare numbers are never read as money elsewhere


def test_bare_rule_ignores_article_numbers_and_years():
    t = "The CBUAE imposed a financial sanction pursuant to Article 14 of Decretal Federal Law No. 20 of 2018."
    assert d.extract_amount(t, "CBUAE")["amount"] is None


@pytest.mark.parametrize("text,amount", [
    ("Mr Naidu undertakes to pay a financial penalty to the DFSA and US$70,000payable as follows", 70000),
    ("undertakes to pay to the DFSA a financial penalty of USD 50,0o0 in relation to the concerns", 50000),
])
def test_ocr_noise_in_numbers(text, amount):
    assert d.extract_amount(text)["amount"] == amount


@pytest.mark.parametrize("text", [
    "But for the discount and his hardship, the DFSA would have imposed a fine of USD187,500 on Mr Arora.",
    "Accordingly, the DFSA considers that a fine of USD150,000 appropriately reflects the seriousness.",
    "Accordingly, the fine figure after Step 2 is a financial penalty of USD 130,000.",
])
def test_counterfactual_and_calculation_sentences_are_not_imposed_amounts(text):
    assert d.extract_amount(text)["amount"] is None


def test_operative_sentence_after_a_calculation_step_is_found():
    t = ("the DFSA considers that a fine of USD 190,000 appropriately reflects the seriousness. "
         "The DFSA has decided to impose a financial penalty of USD 133,000 (the Fine).")
    assert d.extract_amount(t)["amount"] == 133000


def test_review_flags():
    base = {"amount": 50000.0, "text_method": "text_layer", "category": "Decision Notice", "title": "X", "date": "2025"}
    assert d.review_flags({**base, "evidence": "the penalty is suspended and becomes payable if"}) == ["suspended_penalty"]
    assert d.review_flags({**base, "evidence": "imposed a financial sanction of AED 50,000 on each"}) == ["per_entity_amount"]
    assert "multiple_entities_total" in d.review_flags({**base, "evidence": "", "title": "fines on six Exchange Houses"})
    assert d.review_flags({**base, "category": "FMT Decision", "evidence": ""}) == ["appeal_or_review_decision"]
    t = "CBUAE Classification: Public Abu Dhabi (30 October 2016): The Central Bank imposed"
    assert d.review_flags({**base, "evidence": "", "text": t, "date": "30 October 2026"}) == [
        "date_conflict:document_says_30_October_2016"]


def test_us0_dollar_glyph_is_read_as_usd():
    assert d.extract_amount("undertakes to pay a sum of US0$5000 to the DFSA within 30 days")["amount"] == 5000


def test_same_action_flag_needs_a_named_party(monkeypatch, tmp_path):
    rows = pd.DataFrame({"date": ["Sep 2008"] * 4, "category": ["Enforceable Undertaking"] * 4,
                         "title": ["Authorised Individual", "Authorised Individual", "Equitativa (Dubai) Limited",
                                   "Equitativa (Dubai) Limited"], "document_url": ["a", "b", "c", "e"]})
    monkeypatch.setattr(d, "_doc_path", lambda reg, url: tmp_path / f"{url}.pdf")
    for u in "abce":
        (tmp_path / f"{u}.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(d, "document_text", lambda f, reg, ocr=True: ("X undertakes to pay a sum of USD 5,000 " * 20, 1, "text_layer"))
    out = d.extract("DFSA", rows)
    assert list(out.review_flags.str.contains("same_action_other_document")) == [False, False, True, True]
