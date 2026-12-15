"""Gap-closing pieces of the data layer (14 Dec 2026): US penalty amounts, ADGM FSRA, GDELT bulk aggregates,
P-COLD translation plumbing, source-conflict resolutions and the US dev sample. No network; no real data written."""

import json

import numpy as np
import pandas as pd
import pytest

from scenariosense.data import annotation as an
from scenariosense.data import normalise as N
from scenariosense.data import translate as T
from scenariosense.data import us_amounts as U
from scenariosense.data.collectors import adgm, gdelt_bulk
from scenariosense.data.schema import UAE_REGULATORS
from scenariosense.eval import harness as H

# ----------------------------------------------------------------------------- US amounts


@pytest.mark.parametrize("text, want, flag", [
    ("The order requires Wise to pay a $2.5 million civil money penalty and $450,000 in redress.", 2.5e6, None),
    ("FinCEN assessed a civil money penalty of $1,300,000,000. FinCEN will credit $500,000,000 paid to the OCC.",
     1.3e9, None),
    ("ordered to pay disgorgement of $120,000, prejudgment interest of $8,500, and a civil penalty of $50,000.", 5e4, None),
    ("Each violation carries a civil money penalty of up to $25,000 per day.", None, None),
    ("Smith agreed to pay a civil penalty of $100,000 and Jones agreed to pay a civil penalty of $75,000.", None,
     "multiple_penalty_amounts"),
    ("civil penalties totaling $175,000, consisting of a civil penalty of $100,000 and a civil penalty of $75,000.",
     175000.0, "total_of_components"),
    ("The firm paid $3 million in restitution to customers.", None, None),
])
def test_us_penalty_rules(text, want, flag):
    r = U.extract_penalty(text)
    assert r["amount"] == want
    assert (flag in r["flags"]) if flag else r["flags"] == []


def test_disgorgement_is_recorded_but_never_the_amount():
    r = U.extract_penalty("ordered to pay disgorgement of $120,000 and a civil penalty of $50,000.")
    assert r["amount"] == 5e4 and 120000.0 in r["other_amounts"]


class _Resp:
    def __init__(self, code, content=b"<html><main>x</main></html>"):
        self.status_code, self.content = code, content


class _Session:
    def __init__(self, codes):
        self.codes, self.headers, self.calls = list(codes), {}, []

    def get(self, url, timeout=None):
        self.calls.append(url)
        return _Resp(self.codes.pop(0))


def test_fetch_stops_on_a_block_and_never_retries(tmp_path, monkeypatch):
    idx = tmp_path / "idx.csv"
    pd.DataFrame({"url": [f"https://example.test/a{i}" for i in range(3)]}).to_csv(idx, index=False)
    monkeypatch.setattr(U, "DOC_DIR", tmp_path / "docs")
    monkeypatch.setattr(U, "load_spec", lambda: {"sources": {"CFPB": {
        "index": str(idx), "url_column": "url", "kind": "html", "user_agent": "generic", "min_interval_s": 0}}})
    monkeypatch.setattr(U.paths, "ROOT", tmp_path)
    s = _Session([200, 403, 200])
    with pytest.raises(RuntimeError, match="403"):
        U.fetch("CFPB", session=s, sleep=lambda _: None)
    assert len(s.calls) == 2 and s.headers["User-Agent"] == U.GENERIC_UA


def test_sec_fetch_needs_the_fair_access_user_agent():
    assert U.load_spec()["sources"]["SEC"]["user_agent"] == "sec_fair_access"
    assert U.load_spec()["sources"]["FinCEN"]["user_agent"] == "generic"


# ----------------------------------------------------------------------------- ADGM FSRA

ITEMS = {"TotalItems": 2, "RegulatoryTableItems": [
    {"date": "17 Dec 2025", "title": "ADGM FSRA imposes financial penalty for contraventions of AML requirements",
     "actionlink": "https://assets.adgm.com/download/assets/x.pdf/1", "target": "_blank",
     "person": "Payward MENA Holdings Limited", "category": "Final Notice"},
    {"date": "03 Oct 2025", "title": "ADGM FSRA imposes financial penalty for contravention of CRS",
     "actionlink": "https://assets.adgm.com/download/assets/y.pdf/2", "target": "_blank",
     "person": "ACM Limited", "category": "CRS Penalty Notice"}]}


def test_adgm_items_parse_and_adapt(tmp_path):
    rows = adgm.parse_items(json.loads(json.dumps(ITEMS)))
    assert [r["category"] for r in rows] == ["Final Notice", "CRS Penalty Notice"]
    df = pd.DataFrame(rows)
    ev = N.adapt_fsra(df.astype(str), tmp_path / "adgm_fsra_regulatory_actions.csv", "0" * 64)
    assert list(ev["action_type"]) == ["final_notice", "tax_reporting_penalty"]
    assert ev["action_date"].iloc[0] == pd.Timestamp("2025-12-17") and set(ev["date_precision"]) == {"day"}
    assert "tax_reporting_penalty(CRS/FATCA)" in ev["quality_flags"].iloc[1]
    assert ev["source_url"].iloc[0].endswith("x.pdf/1") and ev["entity_type"].iloc[0] == "adgm_firm"


def test_fsra_is_uae_everywhere():
    from scenariosense.baselines.tail import UAE

    assert "FSRA" in UAE_REGULATORS and H.UAE_REGULATORS is UAE_REGULATORS and UAE is UAE_REGULATORS


# ----------------------------------------------------------------------------- GDELT bulk


def test_gdelt_aggregate_keeps_gcc_only_and_uses_the_added_day():
    raw = pd.DataFrame({
        "a1_type": ["BUS", "GOV", "", "BUS"], "a2_type": ["", "", "BUS", ""], "root": ["4", "16", "17", "4"],
        "quad": ["1", "4", "4", "1"], "goldstein": ["1", "-5", "-7", "2"], "mentions": ["10", "2", "4", "1"],
        "articles": ["8", "2", "2", "1"], "tone": ["1.0", "-3.0", "-2.0", "0"], "geo": ["AE", "AE", "SA", "US"],
        "added": ["20240101"] * 4})
    out = gdelt_bulk.aggregate(raw, "http://data.gdeltproject.org/events/20240101.export.CSV.zip")
    assert set(out["country_fips"]) == {"AE", "SA"} and set(out["date"]) == {"2024-01-01"}
    ae = out.set_index("country_fips").loc["AE"]
    assert ae.n_events == 2 and ae.n_articles == 10 and ae.tone_mean_w == pytest.approx((8 * 1 - 3 * 2) / 10)
    assert ae.share_material_conflict == 0.5 and ae.n_reduce_relations == 1 and ae.n_business_actor == 1
    assert out["source_url"].str.startswith("http://data.gdeltproject.org/").all()


# ----------------------------------------------------------------------------- translation plumbing


def test_segments_split_on_chinese_punctuation_and_long_clauses():
    assert T.segments("银行员工挪用资金。客户损失严重！") == ["银行员工挪用资金。", "客户损失严重！"]
    long = "，".join(["这是一个很长的分句"] * 40) + "。"
    segs = T.segments(long)
    assert len(segs) > 1 and all(len(x) <= T.MAX_SEGMENT_CHARS + 10 for x in segs) and "".join(segs) == long
    assert T.segments("") == []


def test_translation_is_pinned_and_resumable(tmp_path, monkeypatch):
    src = pd.DataFrame({"pcold_id": ["1", "2"], "title": ["标题一", "标题二"], "text": ["正文一。", "正文二。"],
                        "basel_L1_label": ["IF", "EF"]})
    proc = tmp_path / "processed"
    proc.mkdir()
    src.to_parquet(proc / "pcold_train.parquet")
    monkeypatch.setattr(T.paths, "PROCESSED_DIR", proc)
    monkeypatch.setattr(T.paths, "ROOT", tmp_path)
    monkeypatch.setattr(T, "CACHE", proc / "cache.jsonl")
    monkeypatch.setattr(T, "OUT", proc / "out.parquet")
    monkeypatch.setattr(T, "SPOTCHECK", tmp_path / "reports" / "spot.md")

    class Fake:
        n = 0

        def text(self, t):
            Fake.n += 1
            return f"EN[{t}]"

    r1 = T.translate_pcold(limit=1, translator=Fake())
    assert r1["translated"] == 1 and r1["remaining"] == 1 and "file" not in r1
    r2 = T.translate_pcold(translator=Fake())
    assert r2["newly_translated"] == 1 and r2["remaining"] == 0 and Fake.n == 4       # 2 items x (title, text)
    out = pd.read_parquet(proc / "out.parquet")
    assert set(out["mt_revision"]) == {T.MT_REVISION} and out["text_en"].iloc[0] == "EN[正文一。]"
    assert (tmp_path / "reports" / "spot.md").exists()


# ----------------------------------------------------------------------------- resolutions + US dev queue


def test_date_resolution_replaces_the_flag_not_the_value():
    url = ("https://centralbank.ae/media/gskiulwt/cbuae-imposes-a-financial-penalty-of-aed-200-000-000-on-a-branch-of"
           "-a-foreign-bank-licensed-in-the-uae-en.pdf")
    ev = pd.DataFrame({"source_url": [url, "other"], "action_date": [pd.Timestamp("2026-10-30")] * 2,
                       "quality_flags": ["x;document_date_conflict:document_says_30_October_2016", "y"]})
    out, n = N._apply_resolutions(ev)
    assert n == 1 and out["action_date"].iloc[0] == pd.Timestamp("2026-10-30")
    assert "document_date_typo_resolved" in out["quality_flags"].iloc[0] and "date_conflict" not in out["quality_flags"].iloc[0]


def test_us_dev_queue_is_seeded_balanced_and_written_once(tmp_path):
    rows = [{"event_id": f"{r}-{i}", "regulator": r, "is_enforcement": True} for r in an.US_DEV_REGULATORS
            for i in range(80)]
    ev = pd.DataFrame(rows + [{"event_id": "DFSA-1", "regulator": "DFSA", "is_enforcement": True}])
    a = an.build_us_dev_queue(ev, out=tmp_path / "a.csv")
    b = an.build_us_dev_queue(ev, out=tmp_path / "b.csv")
    assert a["rows"] == 300 and set(a["by_regulator"].values()) == {60}
    assert pd.read_csv(tmp_path / "a.csv")["event_id"].tolist() == pd.read_csv(tmp_path / "b.csv")["event_id"].tolist()
    with pytest.raises(FileExistsError):
        an.build_us_dev_queue(ev, out=tmp_path / "a.csv")
    assert np.isin(pd.read_csv(tmp_path / "a.csv")["regulator"], an.US_DEV_REGULATORS).all()


# ----------------------------------------------------------------------------- FSRA amount rules (hand-check cases)

from scenariosense.data.documents import extract_amount  # noqa: E402


@pytest.mark.parametrize("text, amount, currency", [
    ("Accordingly, the FSRA has decided to impose a penalty of AED 24,000 on PTL pursuant to subsection 9(1).", 24000, "AED"),
    ("the Regulator has decided to impose on AAF MENA Ltd (AAFM) a financial penalty of $5,000 under section 232.",
     5000, "USD"),
    ("the Regulator has decided to impose on Mr. Tsui a financial penalty of $40,000 under section 232. Were it not for "
     "this discount, the Regulator would have imposed a financial penalty of $50,000 on Mr. Tsui.", 40000, "USD"),
    ("The FSRA has decided to impose a penalty of AED 10,000 on AC pursuant to subsection 9(1) of the CRS Regulations "
     "and a penalty of AED 10,000 on AC pursuant to subsection 9(1) of the FATCA Regulations.", 20000, "AED"),
    ("42. The total penalty/Administrative Fees imposed by the FSRA on Sarwa is AED 36,000.", 36000, "AED"),
    ("Following due consideration, the FSRA has decided to: a. impose a total penalty of AED 35,000 on ABV.", 35000, "AED"),
])
def test_fsra_operative_amounts(text, amount, currency):
    r = extract_amount(text, "FSRA")
    assert (r["amount"], r["currency"]) == (amount, currency)


@pytest.mark.parametrize("text", [
    "4.7. On 10 May 2021, the Regulator imposed a financial penalty of US$10,000 on Emirates Advocates for failing.",
    "A fine of AED 1,000 shall apply for every day the failure continues up to a maximum amount of AED 30,000.",
])
def test_fsra_history_and_schedules_are_not_the_imposed_amount(text):
    assert extract_amount(text, "FSRA")["amount"] is None


def test_fsra_rules_do_not_touch_other_regulators():
    t = "the FSRA has decided to impose a penalty of AED 24,000 on PTL."
    assert extract_amount(t, "DFSA")["amount"] is None and extract_amount(t, "FSRA")["amount"] == 24000


def test_us_amount_own_determination_and_scale_conflict():
    from scenariosense.data.us_amounts import extract_penalty as e

    r = e("On February 15, 2018, the OCC assessed a $75 million civil money penalty against U.S. Bank. "
          "FinCEN has determined that the penalty in this matter will be $185 million.")
    assert r["amount"] == 185_000_000 and "own_determination" in r["flags"]
    assert e("FinCEN hereby imposes a penalty in the amount of $60,000,000. FinCEN may impose a civil money "
             "penalty of $57,317 for each violation.")["amount"] == 60_000_000
    r = e("The order requires the defendants to pay $950,000 million in civil money penalties.")
    assert r["amount"] is None and any(f.startswith("source_scale_conflict") for f in r["flags"])
    assert e("The order requires Acme to pay a $4.1 million civil money penalty.")["amount"] == 4_100_000.0
