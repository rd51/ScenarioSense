"""S5 audit log: hash chain, tamper detection, anchors, redaction, lineage, and the card's audit trail."""

from __future__ import annotations

import json

import pytest

from scenariosense.observability import audit as A
from test_card import idx  # noqa: F401 - fixture

FAKE_KEY = "fake-test-key-0000"          # a made-up value, never a real credential


@pytest.fixture
def log(tmp_path):
    cfg = A.load_config()
    cfg["audit"]["anchor_every"] = 0
    return A.AuditLog("t", directory=tmp_path, cfg=cfg, redactor=A.Redactor(cfg, secret_values={"FRED_API_KEY": FAKE_KEY}))


def fill(log, n=4):
    out, prev = [], []
    for i in range(n):
        r = log.append("step", {"i": i}, layer="S3", actor="test", subject="EV1" if i % 2 == 0 else "EV2", refs=prev)
        out.append(r)
        prev = [r["hash"]]
    return out


def lines(log):
    return log.path.read_text(encoding="utf-8").splitlines()


def write(log, ls):
    log.path.write_text("\n".join(ls) + "\n", encoding="utf-8")


def test_records_chain_and_verify(log):
    recs = fill(log)
    assert [r["seq"] for r in recs] == [0, 1, 2, 3]
    assert recs[0]["prev"] == "0" * 64 and all(b["prev"] == a["hash"] for a, b in zip(recs, recs[1:]))
    v = log.verify()
    assert v.ok and v.n_records == 4 and v.head == recs[-1]["hash"]
    assert not log.lock_path.exists()


def test_an_edited_record_is_detected(log):
    fill(log)
    ls = lines(log)
    r = json.loads(ls[1]); r["payload"]["i"] = 99
    ls[1] = json.dumps(r)
    write(log, ls)
    v = log.verify()
    assert not v.ok and v.first_bad_seq == 1 and "edited" in v.problem


def test_a_deleted_or_reordered_record_is_detected(log):
    fill(log)
    ls = lines(log)
    write(log, ls[:1] + ls[2:])
    assert not log.verify().ok
    write(log, [ls[0], ls[2], ls[1], ls[3]])
    assert not log.verify().ok


def test_a_rehashed_edit_still_breaks_the_chain(log):
    fill(log)
    ls = lines(log)
    r = json.loads(ls[1]); r["payload"]["i"] = 99; r["hash"] = A.record_hash(r)
    ls[1] = A.canonical(r)
    write(log, ls)
    v = log.verify()
    assert not v.ok and v.first_bad_seq == 2 and "chain broken" in v.problem


def test_truncation_is_caught_once_anchored(log):
    fill(log)
    a = log.anchor(note="t")
    assert a["n_records"] == 4 and log.verify().anchors_checked == 1
    write(log, lines(log)[:3])
    v = log.verify()
    assert not v.ok and "truncated" in v.problem


def test_anchors_are_written_every_n_records(tmp_path):
    cfg = A.load_config()
    cfg["audit"]["anchor_every"] = 2
    log = A.AuditLog("n", directory=tmp_path, cfg=cfg, redactor=A.Redactor(cfg, secret_values={}))
    fill(log, 5)
    assert len(log.anchor_path.read_text(encoding="utf-8").splitlines()) == 2
    assert log.verify().anchors_checked == 2


def test_secrets_are_redacted_by_key_and_by_value(log):
    r = log.append("call", {"api_key": "plain-secret-zq", "headers": {"Authorization": "Bearer x"}, "max_tokens": 512,
                            "note": f"url?key={FAKE_KEY}&x=1", "list": [FAKE_KEY]}, layer="S1", actor="t")
    text = log.path.read_text(encoding="utf-8")
    assert FAKE_KEY not in text and "plain-secret-zq" not in text and "Bearer x" not in text
    assert r["payload"]["api_key"] == "[REDACTED:api_key]" and r["payload"]["max_tokens"] == 512
    assert r["payload"]["note"] == "url?key=[REDACTED:FRED_API_KEY]&x=1"
    assert log.verify().ok


def test_bad_input_is_refused(log):
    with pytest.raises(A.AuditError):
        log.append("x", {}, layer="S9", actor="t")
    with pytest.raises(A.AuditError):
        log.append("x", "not a dict", layer="S1", actor="t")
    with pytest.raises(A.AuditError):
        A.AuditLog("../escape", directory=log.dir)


def test_refs_must_point_backwards(log):
    fill(log, 2)
    ls = lines(log)
    r = json.loads(ls[0]); r["refs"] = ["f" * 64]; r["hash"] = A.record_hash(r)
    write(log, [A.canonical(r)])
    assert "refers to a record" in log.verify().problem


def test_trace_and_lineage(log):
    recs = fill(log)
    assert [r["seq"] for r in log.trace("EV1")] == [0, 2]
    assert [r["seq"] for r in log.lineage(recs[2]["hash"])] == [0, 1, 2]
    with pytest.raises(A.AuditError):
        log.lineage("0" * 64)


def test_a_stale_lock_is_broken_but_a_live_one_times_out(log, monkeypatch):
    log.dir.mkdir(parents=True, exist_ok=True)
    log.lock_path.write_text("123")
    log.cfg["audit"]["lock_timeout_s"] = 0.2
    with pytest.raises(A.AuditError, match="locked"):
        log.append("x", {}, layer="S1", actor="t")
    log.cfg["audit"]["stale_lock_s"] = 0
    assert log.append("x", {}, layer="S1", actor="t")["seq"] == 0


def test_the_card_leaves_a_linked_audit_trail(tmp_path, idx):
    from scenariosense.llm import ScriptedLLM
    from scenariosense.rag import card as K
    from test_card import TRIGGER_TEXT, reply

    index = idx
    cfg = A.load_config()
    log = A.AuditLog("cards", directory=tmp_path, cfg=cfg, redactor=A.Redactor(cfg, secret_values={}))
    g = K.ScenarioCardGenerator(ScriptedLLM(lambda m, s: reply()), index, audit=log)
    card, _ = g.assess("EV1", TRIGGER_TEXT, as_of="2023-03-01")
    kinds = [r["kind"] for r in log.trace("EV1")]
    assert kinds == ["retrieval", "llm_call", "evidence_gate", "scenario_card"]
    lin = log.lineage(card.provenance["audit"]["card_record"])
    assert [r["kind"] for r in lin] == kinds and log.verify().ok
    assert card.provenance["audit"]["evidence_gate"] == lin[2]["hash"]
