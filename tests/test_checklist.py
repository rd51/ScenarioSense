"""Expert checklist baseline (H5): the shipped template is blank and cannot be frozen; validation against the shared
vocabularies; freeze / tamper detection; deterministic application; the protocol guard.

The checklist used here is a TEST FIXTURE with arbitrary entries - it is not expert content and says nothing about
which failure paths or articles belong to which event type."""

from __future__ import annotations

import copy

import pandas as pd
import pytest
import yaml

from scenariosense.baselines import checklist as C
from scenariosense.eval import harness as H
from scenariosense.eval import prereg


def _fixture(tmp_path):
    cl = copy.deepcopy(C.load())
    cl.update(status="team_written", authors=["TEST FIXTURE"], written_on="2026-12-15",
              notes="TEST FIXTURE - arbitrary entries, not expert content")
    cl["event_types"]["CPBP"].update(failure_paths=["FP10"], articles=["7"], questions=["Q-a"])
    cl["event_types"]["CPBP"]["L2"]["product_flaws"].update(failure_paths=["FP07", "FP10"], articles=["12"])
    cl["keyword_rules"] = [{"id": "KW01", "any_of": ["exchange house"], "failure_paths": ["FP03"], "articles": ["9"],
                            "questions": ["Q-b"]}]
    p = tmp_path / "expert_checklist_v1.yaml"
    p.write_text(yaml.safe_dump(cl, sort_keys=False), encoding="utf-8")
    return p, cl


def test_shipped_template_is_blank_valid_and_cannot_be_frozen():
    cl = C.load()
    errors, warnings = C.validate(cl)
    assert errors == [] and len(warnings) == 7                  # one "flags nothing" warning per Basel L1 type
    assert cl["status"] == "template_not_written" and not cl["authors"]
    with pytest.raises(C.ChecklistError, match="team_written"):
        C.freeze(C.CHECKLIST)
    assert not C.lock_path(C.CHECKLIST).exists()


def test_validation_uses_the_shared_vocabularies(tmp_path):
    _, cl = _fixture(tmp_path)
    assert C.validate(cl, require_written=True)[0] == []
    bad = copy.deepcopy(cl)
    bad["event_types"]["EF"]["failure_paths"] = ["FP42"]
    bad["event_types"]["EF"]["articles"] = ["99"]
    bad["event_types"]["IF"]["name"] = "Fraud"
    errs = " ".join(C.validate(bad)[0])
    assert "FP42" in errs and "'99'" in errs and "Basel's name" in errs
    del bad["event_types"]["DPA"]
    assert any("exactly the Basel L1 codes" in e for e in C.validate(bad)[0])


def test_freeze_then_any_edit_is_refused(tmp_path):
    p, _ = _fixture(tmp_path)
    lock = C.freeze(p)
    assert lock["sha256"] == C.sha256(p) and lock["authors"] == ["TEST FIXTURE"]
    assert C.freeze(p) == lock                                   # identical content: same lock
    assert C.verify(p)["matches"]
    p.write_text(p.read_text(encoding="utf-8").replace("Q-a", "Q-a edited"), encoding="utf-8")
    assert not C.verify(p)["matches"]
    with pytest.raises(C.ChecklistError, match="changed after it was frozen"):
        C.freeze(p)


def test_apply_is_deterministic_and_adds_l2_and_keyword_entries(tmp_path):
    _, cl = _fixture(tmp_path)
    card = C.apply(cl, "E1", "CPBP", "analyst", l2=["product_flaws", "nope"],
                   trigger_text="An Exchange House failed to report")
    assert card.failure_paths == ["FP10", "FP07", "FP03"]        # L1, then L2 additions, deduplicated
    assert card.articles == ["7", "12", "9"] and card.questions == ["Q-a", "Q-b"]
    assert card.l2 == ["product_flaws"] and card.matched_rules == ["KW01"]
    assert any("nope" in p for p in card.problems)
    assert card.band_low_usd is None and card.risk_rating is None and "no numbers" in card.numbers_from
    v = card.view()
    assert v.event_type == "CPBP" and v.band_mid is None and v.articles == frozenset({"7", "12", "9"})
    assert C.apply(cl, "E2", None, "dl1").failure_paths == []
    with pytest.raises(C.ChecklistError, match="gold"):
        C.apply(cl, "E3", "CPBP", "gold")


def test_protocol_guard(tmp_path):
    p, _ = _fixture(tmp_path)
    df = pd.DataFrame({"event_id": ["S1"], "text": ["exchange house"], "is_synthetic": [True]})
    base = C.ChecklistBaseline(p)
    cards = base.assess(H.open_protocol("synthetic"), df, {"S1": {"event_type": "CPBP", "source": "analyst"}})
    assert cards[0].matched_rules == ["KW01"] and cards[0].frozen is False
    real = H.Protocol(prereg.load(), "test-sha", "real")         # stands in for an approved protocol
    with pytest.raises(C.ChecklistError, match="frozen and unmodified"):
        base.assess(real, df.assign(is_synthetic=False), {})
    C.freeze(p)
    cards = C.ChecklistBaseline(p).assess(real, df.assign(is_synthetic=False),
                                          {"S1": {"event_type": "CPBP", "source": "dl1"}})
    assert cards[0].frozen and cards[0].event_type_source == "dl1"


def test_hash_ignores_line_endings(tmp_path):
    p, _ = _fixture(tmp_path)
    lock = C.freeze(p)
    p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))   # a CRLF checkout
    assert C.verify(p)["matches"] and C.freeze(p) == lock
