"""H5 evaluation runner: card normalisation, the blinded sheet round trip, scoring and the decision, on synthetic
events and cards (never evidence)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scenariosense.baselines.checklist import ChecklistCard
from scenariosense.baselines.single_llm import BaselineCard
from scenariosense.eval import h5
from scenariosense.eval import harness as H
from scenariosense.eval import prereg
from scenariosense.rag.card import ScenarioCard


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def test_decision_with_calibration(proto):
    ev, recs, ann = h5.simulate(n=40, n_amounts=12, seed=0)
    out = h5.run(proto, ev, recs, ann)
    p = out["primary"]
    d = p["details"]
    assert p["outcome"] == "supported", d
    assert set(d["metrics"]) == {"completeness", "traceability", "regulatory_fit"}
    assert "expert checklist" not in d["metrics"]["traceability"]["means"]                # no sourced claims
    assert d["calibration_state"] in ("non_inferior", "inferior") and d["calibration"]["n"] == 12
    assert d["counts"]["unannotated_items"] == 0


def test_precondition_and_cutoff(proto):
    ev, recs, ann = h5.simulate(n=40, seed=1)
    ev.loc[:15, "action_date"] = pd.Timestamp("2023-06-01")                          # before the LLM cutoff
    p = h5.run(proto, ev, recs, ann)["primary"]
    assert p["outcome"] == "not_testable" and p["details"]["events_before_cutoff_excluded"] == 16


def test_calibration_not_assessable_below_ten_amounts(proto):
    ev, recs, ann = h5.simulate(n=40, n_amounts=6, seed=2)
    assert h5.run(proto, ev, recs, ann)["primary"]["details"]["calibration_state"] == "not_assessable"


def test_normalise_every_card_type():
    sc = ScenarioCard("E1", "2025-01-01", "u")
    sc.failure_paths = [{"section": "failure_path", "code": "FP02", "statement": "no CDD", "quotes": {"c1": "q"}}]
    sc.articles = [{"section": "article", "code": "8.9", "article": "8.9", "statement": "residency",
                    "quotes": {"c2": "r"}}]
    sc.severity_band_usd = {"low": 1e5, "high": 1e6}
    r = h5.normalise("ScenarioSense", sc)
    assert [f["statement"] for f in r["fp_items"]] == ["no CDD"] and r["articles"] == ["8.9"]
    assert len(r["claims"]) == 2 and '"q"' in r["claims"][0]["source"] and r["band"] == (1e5, 1e6)

    ck = ChecklistCard("E1", failure_paths=["FP02"], articles=["7"])
    r = h5.normalise("expert checklist", ck)
    assert r["fp_items"][0]["statement"] != "FP02" and r["claims"] == [] and r["band"] is None   # code hidden

    bc = BaselineCard("E1")
    bc.failure_paths, bc.articles, bc.band_low_usd, bc.band_high_usd = ["weak KYC"], ["7"], 10.0, 5.0
    bc.claims = [{"claim": "a", "source": "[P1#0]"}, {"claim": "b", "source": "none"},
                 {"claim": "c", "source": "XYZ#9"}, {"claim": "d", "source": "TRIGGER"}]
    r = h5.normalise("LLM + raw retrieval", bc, offered=["P1#0"], source_text=lambda c: f"text of {c}",
                     trigger="the trigger")
    assert r["band"] is None                                                           # low > high: no band
    assert r["claims"][0]["source"] == "[P1#0] text of P1#0" and r["claims"][1]["no_source"]
    assert "not one of the offered" in r["claims"][2]["source"]
    assert r["claims"][3]["source"] == "[TRIGGER] the trigger" and not r["claims"][3]["no_source"]


def test_blinded_sheet_round_trip(tmp_path, proto):
    ev, recs, ann = h5.simulate(n=4, seed=3)
    sheet, key = h5.export_sheet(recs, "t", out_dir=tmp_path)
    df = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    assert "system" not in " ".join(df.columns) and len(df) == sum(len(r["fp_items"]) + len(r["claims"]) for r in recs)
    with pytest.raises(ValueError, match="unfilled"):
        h5.import_sheet(sheet, key)
    truth = ann.set_index("item_id")
    import json
    k = json.loads(key.read_text())
    df["fp_code"] = [truth.at[k[r]["item_id"], "fp_code"] if t == "failure_path" else ""
                     for r, t in zip(df["row_id"], df["item_type"])]
    df["supported"] = ["y" if t == "claim" and truth.at[k[r]["item_id"], "supported"] else ("n" if t == "claim" else "")
                       for r, t in zip(df["row_id"], df["item_type"])]
    df.to_csv(sheet, index=False)
    back = h5.import_sheet(sheet, key)
    per1, _, _ = h5.score(ev, recs, back)
    per2, _, _ = h5.score(ev, recs, ann)
    for m in per1:
        for s in per1[m]:
            assert np.allclose(per1[m][s], per2[m][s], equal_nan=True)


def test_missing_card_scores_zero_and_guards(proto):
    ev, recs, ann = h5.simulate(n=40, seed=4)
    recs = [r for r in recs if not (r["system"] == "single LLM" and r["event_id"] == "SIM-H5-0")]
    per, _, counts = h5.score(ev, recs, ann)
    assert counts["missing_card"]["single LLM"] == 1 and per["completeness"]["single LLM"][0] == 0.0
    with pytest.raises(H.ProtocolError, match="UAE"):
        h5.run(proto, ev.assign(regulator="OCC"), recs, ann)
    real = H.Protocol(prereg.load(), "test-sha", "real")                       # stands in for an approved protocol
    with pytest.raises(H.ProtocolError, match="not annotated"):
        h5.run(real, ev.assign(is_synthetic=False), recs, ann.iloc[5:])
    with pytest.raises(H.ProtocolError, match="never saved"):
        h5.save({"mode": "synthetic"})
