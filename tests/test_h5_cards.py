"""H5 card-generation stage: all four systems on the same synthetic events with a scripted LLM and a hand-written
fixture index; records, cards and the blinded sheet come out, and the records score."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from scenariosense.eval import h5, h5_cards
from scenariosense.eval import harness as H
from scenariosense.llm import ScriptedLLM
from scenariosense.rag import corpus as C
from scenariosense.rag import index as I
from test_rag import bow_embed, chunk

TRIGGER = "An exchange house failed to file suspicious transaction reports."


@pytest.fixture
def idx():
    rows = pd.DataFrame([
        chunk("P1#0", "uae_precedents", "exchange house failed to report suspicious transactions", "P1", "2021-05-01"),
        chunk("US1#0", "us_precedents", "bank failed to file suspicious activity reports", "US1", "2018-01-01",
              reg="FinCEN"),
        chunk("C1-2026-art7", "regulation", "CBUAE C 1/2026 Article 7 - Internal Control System.", reg="CBUAE",
              art="7"),
    ])
    cfg = C.load_config()
    cfg["retrieval"]["lexical"]["min_df"] = 1
    return I.RagIndex(rows, bow_embed(rows["text"].tolist()), bow_embed, cfg)


S3 = {"event_type": {"code": "CPBP", "evidence": [{"source": "TRIGGER", "quote": "failed to file suspicious"}]},
      "failure_paths": [{"code": "FP03", "statement": "suspicious transactions were not reported",
                         "evidence": [{"source": "TRIGGER", "quote": "failed to file suspicious transaction reports"}]}],
      "control_gaps": [], "assumptions": ["a licensed exchange house"],
      "articles": [{"article": "7", "statement": "internal controls failed",
                    "evidence": [{"source": "C1-2026-art7", "quote": "Internal Control System"}]}]}
BASE = {"event_type": "CPBP", "failure_paths": ["STRs not filed"], "control_gaps": [], "articles": ["7"],
        "severity_band_usd": {"low": 1e5, "high": 1e7}, "risk_rating": 4, "assumptions": [],
        "claims": [{"claim": "STRs were not filed", "source": "TRIGGER"},
                   {"claim": "a similar case", "source": "[P1#0]"}, {"claim": "fines are common", "source": "none"}]}


def _llm():
    return ScriptedLLM(lambda m, s: json.dumps(BASE if "claims" in s["properties"] else S3))


def _events(n=3):
    return pd.DataFrame({"event_id": [f"S{i}" for i in range(n)], "text": TRIGGER, "regulator": "CBUAE",
                         "action_date": pd.Timestamp("2025-03-01"), "date_precision": "day", "source_url": "u",
                         "is_synthetic": True, "gold_failure_paths": [["FP03"]] * n,
                         "gold_c1_2026_articles": [["7"]] * n, "amount_usd": float("nan")})


def dl1(text):
    return "CPBP", {"CPBP": 0.9}


def band(eid, trig, as_of):
    return {"low": 1e5, "high": 1e7, "level": 0.9, "model_ref": "DL-2:test"}


def test_all_four_systems_on_the_same_events(tmp_path, idx):
    proto = H.open_protocol("synthetic")
    ev = _events()
    out = h5_cards.generate(proto, ev, _llm(), idx, dl1, band, name="t", out_dir=tmp_path)
    recs = out["records"]
    assert {(r["event_id"], r["system"]) for r in recs} == {(e, s) for e in ev.event_id for s in h5.SYSTEMS}
    ss = next(r for r in recs if r["system"] == "ScenarioSense")
    assert ss["band"] == (1e5, 1e7) and [f["statement"] for f in ss["fp_items"]] == ["suspicious transactions were not reported"]
    raw = next(r for r in recs if r["system"] == "LLM + raw retrieval")
    srcs = [c["source"] for c in raw["claims"]]
    assert srcs[0].startswith("[TRIGGER] An exchange") and srcs[1].startswith("[P1#0] exchange house") and raw["claims"][2]["no_source"]
    single = next(r for r in recs if r["system"] == "single LLM")
    assert single["band"] == (1e5, 1e7)                                         # the LLM's own band, its comparator
    back = h5_cards.load_records(out["records_file"])
    assert len(back) == len(recs)
    for b, r in zip(back, recs):
        assert b["band"] == r["band"] and {k: v for k, v in b.items() if k != "band"} == \
            json.loads(json.dumps({k: v for k, v in r.items() if k != "band"}))
    assert out["cards_file"].exists() and out["key"].exists() and out["counts"]["sheet_rows"] > 0
    sheet = pd.read_csv(out["sheet"], dtype=str, keep_default_na=False)
    assert "system" not in " ".join(sheet.columns) and set(sheet["item_type"]) == {"failure_path", "claim"}


def test_records_score_after_annotation(tmp_path, idx):
    proto = H.open_protocol("synthetic")
    ev = _events()
    out = h5_cards.generate(proto, ev, _llm(), idx, dl1, band, name="t", out_dir=tmp_path)
    df = pd.read_csv(out["sheet"], dtype=str, keep_default_na=False)
    df["fp_code"] = ["FP03" if t == "failure_path" else "" for t in df["item_type"]]
    df["supported"] = ["y" if t == "claim" else "" for t in df["item_type"]]
    df.to_csv(out["sheet"], index=False)
    ann = h5.import_sheet(out["sheet"], out["key"])
    per, _, counts = h5.score(ev, h5_cards.load_records(out["records_file"]), ann)
    assert counts["unannotated_items"] == 0
    assert per["completeness"]["ScenarioSense"] == [1.0, 1.0, 1.0]
    assert per["traceability"]["single LLM"][0] == pytest.approx(2 / 3)         # the 'none' claim is unsupported


def test_a_band_must_name_dl2(tmp_path, idx):
    proto = H.open_protocol("synthetic")
    with pytest.raises(ValueError, match="DL-2"):
        h5_cards.generate(proto, _events(1), _llm(), idx, dl1, lambda *a: {"low": 1, "high": 2, "level": 0.9,
                                                                            "model_ref": "LLM"}, out_dir=tmp_path)


def test_guards(tmp_path, idx):
    proto = H.open_protocol("synthetic")
    with pytest.raises(H.ProtocolError, match="LLM cutoff"):
        h5_cards.generate(proto, _events(1).assign(action_date=pd.Timestamp("2023-01-01")), _llm(), idx, dl1,
                          out_dir=tmp_path)
    with pytest.raises(H.ProtocolError):
        h5_cards.generate(proto, _events(1).assign(is_synthetic=False), _llm(), idx, dl1, out_dir=tmp_path)
