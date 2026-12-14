"""Gold-annotation workflow on a small made-up queue (the real queue is never written by tests)."""

import pandas as pd
import pytest

from scenariosense.data import annotation as an
from scenariosense.data.pipeline import QUEUE_COLUMNS


def _queue(tmp_path, rows):
    q = pd.DataFrame([{c: "" for c in QUEUE_COLUMNS} | r for r in rows])
    p = tmp_path / "queue.csv"
    q.to_csv(p, index=False)
    return p


ROWS = [
    {"event_id": "E1", "regulator": "DFSA", "a1_basel_L1": "CPBP", "a2_basel_L1": "CPBP",
     "a1_failure_paths": "FP02; FP03", "a2_failure_paths": "fp03,FP02", "a1_c1_2026_articles": "7",
     "a2_c1_2026_articles": "7"},
    {"event_id": "E2", "regulator": "CBUAE", "a1_basel_L1": "CPBP", "a2_basel_L1": "EDPM",
     "a1_failure_paths": "FP08", "a2_failure_paths": "FP08", "a1_c1_2026_articles": "15",
     "a2_c1_2026_articles": "15.2.1"},
    {"event_id": "E3", "regulator": "VARA", "a1_basel_L1": "CPBP"},
]


def test_taxonomy_and_set_parsing():
    codes = an.failure_path_codes()
    assert "FP01" in codes and "FP99" in codes and len(codes) == 21
    assert an.split_set("fp02; FP03,FP02 ;") == ["FP02", "FP03"] and an.split_set("") == []
    assert an.article_ok("7") and an.article_ok("8.9") and an.article_ok("15.2.1")
    assert not an.article_ok("42") and not an.article_ok("Art 7")


def test_sheets_hold_only_own_columns_and_import_back(tmp_path):
    q = _queue(tmp_path, ROWS)
    sheet = an.export_sheet("a2", queue=q, out_dir=tmp_path)
    s = pd.read_csv(sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert not any(c.startswith(("a1_", "adjudicat")) for c in s.columns) and "a2_basel_L1" in s.columns
    with pytest.raises(FileExistsError):
        an.export_sheet("a2", queue=q, out_dir=tmp_path)                  # never overwrites work
    s.loc[s.event_id == "E3", "a2_basel_L1"] = "IF"
    s.to_csv(sheet, index=False, encoding="utf-8-sig")
    assert an.import_sheet("a2", sheet, queue=q)["rows_changed"] == 1
    back = an.load_queue(q)
    assert back.loc[back.event_id == "E3", "a2_basel_L1"].item() == "IF"
    assert back.loc[back.event_id == "E1", "a1_basel_L1"].item() == "CPBP"  # other annotator untouched
    s["a1_basel_L1"] = "X"
    s.to_csv(sheet, index=False, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="not a2's"):
        an.import_sheet("a2", sheet, queue=q)


def test_check_flags_invalid_codes_not_blanks(tmp_path):
    q = an.load_queue(_queue(tmp_path, ROWS + [{"event_id": "E4", "a1_basel_L1": "Fraud",
                                                "a1_failure_paths": "FP77", "a1_c1_2026_articles": "99"}]))
    r = an.check(q)
    assert {p["value"] for p in r["problems"]} == {"Fraud", "FP77", "99"}
    assert r["labelled"]["a1"] == 4 and r["labelled"]["a2"] == 2


def test_kappa_by_hand():
    assert an.cohen_kappa(list("AABB"), list("AABB")) == 1.0
    assert an.cohen_kappa(list("AABB"), list("ABAB")) == pytest.approx(0.0)
    # po = 0.8, pe = 0.6*0.4 + 0.4*0.6 = 0.48 -> (0.8-0.48)/0.52
    assert an.cohen_kappa(list("AAABB"), list("AABBB")) == pytest.approx((0.8 - 0.48) / 0.52)


def test_agreement_and_finalise(tmp_path, monkeypatch):
    monkeypatch.setattr(an, "ADJUDICATION_CSV", tmp_path / "adj.csv")
    q = an.load_queue(_queue(tmp_path, ROWS))
    r = an.agreement(q)
    assert r["rows_both_done"] == 2 and r["disagreements"] == 1 and r["basel_L1"]["raw_agreement"] == 0.5
    adj = pd.read_csv(tmp_path / "adj.csv")
    assert adj["fields_in_dispute"].item() == "basel_L1;c1_2026_articles"   # set fields compare as sets
    f = an.finalise(q, write=False)
    assert f["gold_rows"] == 1 and f["awaiting_adjudication"] == 1         # E2 waits; E3 has one annotator
    q.loc[q.event_id == "E2", ["adjudicated_basel_L1", "adjudicated_c1_2026_articles", "adjudicator"]] = \
        ["EDPM", "15", "XY"]
    f = an.finalise(q, write=False)
    assert f["gold_rows"] == 2 and f["awaiting_adjudication"] == 0
    q.loc[q.event_id == "E1", "a1_failure_paths"] = "FP55"
    with pytest.raises(ValueError, match="invalid"):
        an.finalise(q, write=False)
