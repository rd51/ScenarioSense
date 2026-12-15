"""S6 serving: DuckDB store, FastAPI app (TestClient, scripted LLM, fixture index), scheduler, cockpit."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scenariosense import paths
from scenariosense.llm import ScriptedLLM
from scenariosense.observability import audit as A
from scenariosense.serving import app as APP
from scenariosense.serving import scheduler as SCH
from scenariosense.serving import store as S
from test_card import TRIGGER_TEXT, idx, reply  # noqa: F401 - idx is a fixture


@pytest.fixture
def tables(tmp_path):
    ev = pd.DataFrame([
        {"event_id": "EV1", "regulator": "DFSA", "jurisdiction": "UAE-DIFC", "action_date": pd.Timestamp("2023-03-01"),
         "date_precision": "day", "entity": "X Exchange", "is_enforcement": True, "basel_L1_label": "CPBP",
         "basel_L1_label_source": "rule", "amount": 100000.0, "currency": "USD", "amount_usd": 100000.0,
         "description": "Fine on X Exchange", "source_url": "https://example.org/self", "is_synthetic": False},
        {"event_id": "EV2", "regulator": "OCC", "jurisdiction": "US", "action_date": pd.Timestamp("2019-06-01"),
         "date_precision": "month", "entity": "Y Bank", "is_enforcement": True, "basel_L1_label": "EF",
         "basel_L1_label_source": "rule", "amount": float("nan"), "currency": None, "amount_usd": float("nan"),
         "description": "Cease and desist", "source_url": "https://example.org/occ", "is_synthetic": False},
        {"event_id": "SYN1", "regulator": "DFSA", "jurisdiction": "UAE-DIFC", "action_date": pd.Timestamp("2024-01-01"),
         "date_precision": "day", "entity": "Synthetic", "is_enforcement": True, "basel_L1_label": "IF",
         "basel_L1_label_source": "synthetic", "amount": 1.0, "currency": "USD", "amount_usd": 1.0,
         "description": "synthetic row", "source_url": "https://example.org/syn", "is_synthetic": True},
    ])
    docs = pd.DataFrame([{"source_url": "https://example.org/self", "text": TRIGGER_TEXT + " " + "detail " * 80}])
    ev.to_parquet(tmp_path / "events.parquet")
    docs.to_parquet(tmp_path / "docs.parquet")
    return {"events": tmp_path / "events.parquet", "uae_documents": tmp_path / "docs.parquet"}


@pytest.fixture
def svc(tables, idx, tmp_path):
    cfg = S.load_config()
    acfg = A.load_config()
    return APP.Services(cfg=cfg, store_factory=lambda: S.Store(cfg, tables), index_factory=lambda: idx,
                        llm_factory=lambda: ScriptedLLM(lambda m, s: reply()),
                        audit_factory=lambda n: A.AuditLog(n, directory=tmp_path / "audit", cfg=acfg,
                                                          redactor=A.Redactor(acfg, secret_values={})))


@pytest.fixture
def client(svc):
    return TestClient(APP.create_app(svc))


# ----------------------------------------------------------------------------- store


def test_store_filters_and_never_serves_synthetic_rows(tables):
    st = S.Store(tables=tables)
    r = st.events()
    assert r["total"] == 2 and {x["event_id"] for x in r["rows"]} == {"EV1", "EV2"}
    assert st.events(regulator="DFSA")["total"] == 1 and st.events(jurisdiction="UAE")["total"] == 1
    assert st.events(since="2020-01-01")["total"] == 1 and st.events(q="bank")["total"] == 1
    assert st.event("EV2")["amount"] is None                          # NaN -> null, never a made-up number
    assert st.events(limit=10_000)["limit"] == st.cfg["api"]["max_limit"]
    assert st.events(q="'; DROP TABLE events; --")["total"] == 0      # parameterised
    ev, text = st.trigger_text("EV1")
    assert text.startswith(TRIGGER_TEXT) and st.trigger_text("EV2")[1] == "Cease and desist"


def test_store_reports_missing_tables(tmp_path):
    st = S.Store(tables={"events": tmp_path / "none.parquet"})
    assert st.available == {"events": False}
    with pytest.raises(LookupError):
        st.events()


@pytest.mark.skipif(not paths.EVENTS_PARQUET.exists(), reason="no built event table")
def test_store_reads_the_real_event_table():
    st = S.Store()
    assert st.events(regulator="DFSA", limit=5)["total"] > 0
    assert all(r["source_url"] for r in st.events(limit=20)["rows"])


# ----------------------------------------------------------------------------- api


def test_health_and_events(client):
    h = client.get("/health").json()
    assert h["orbit"] == 2 and "never decides" in h["disclaimer"] and h["audit"]["ok"]
    assert client.get("/events", params={"regulator": "OCC"}).json()["total"] == 1
    assert client.get("/events/EV1").json()["entity"] == "X Exchange"
    assert client.get("/events/NOPE").status_code == 404


def test_retrieve_applies_the_time_guard(client):
    r = client.post("/retrieve", json={"query": "suspicious transactions reported", "as_of": "2023-03-01",
                                        "exclude_event_id": "EV1"}).json()
    ids = {h["chunk_id"] for h in r["hits"]}
    assert ids and not ids & {"LATE#0", "SELF#0"}


def test_gate_endpoint(client):
    r = client.post("/gate", json={"as_of": "2023-03-01", "claims": [
        {"text": "STRs were not reported", "citations": ["P1#0"], "quote": "did not report suspicious transactions"},
        {"text": "Losses reached 40 million"}]}).json()
    assert r["n_claims"] == 2 and r["n_passed"] == 1


def test_cards_are_generated_live_logged_and_carry_no_llm_numbers(client, svc):
    r = client.post("/cards", json={"event_id": "EV1"})
    assert r.status_code == 200, r.text
    c = r.json()["card"]
    assert c["as_of"] == "2023-03-02" and c["severity_band_usd"] is None and c["risk_rating"] is None
    assert "SELF#0" not in c["provenance"]["sources_offered"]
    rec = c["provenance"]["audit"]["card_record"]
    log = svc.audit(None)
    assert [x["kind"] for x in log.trace("EV1")] == ["retrieval", "llm_call", "evidence_gate", "scenario_card"]
    assert client.get("/audit/main/verify").json()["ok"]
    assert [x["kind"] for x in client.get(f"/audit/main/lineage/{rec}").json()][-1] == "scenario_card"
    assert client.post("/cards", json={"event_id": "EV1", "trigger": "x"}).status_code == 422
    assert client.post("/cards", json={"trigger": "an outage at a bank"}).status_code == 422   # needs as_of
    assert client.post("/cards", json={"event_id": "NOPE"}).status_code == 404


def test_only_one_card_at_a_time(client, svc):
    svc.card_lock.acquire()
    try:
        assert client.post("/cards", json={"event_id": "EV1"}).status_code == 429
    finally:
        svc.card_lock.release()


def test_the_committee_records_its_own_decision(client):
    rec = client.post("/cards", json={"event_id": "EV1"}).json()["card"]["provenance"]["audit"]["card_record"]
    body = {"card_record": rec, "decision": "accept_with_changes", "committee": "Operational Risk Committee",
            "rationale": "Accept FP03; add sanctions screening review before sign-off."}
    r = client.post("/committee/decisions", json=body)
    assert r.status_code == 200 and "system made no decision" in r.json()["note"]
    got = client.get("/committee/decisions", params={"card_record": rec}).json()
    assert len(got) == 1 and got[0]["payload"]["decided_by"] == "human committee"
    assert client.post("/committee/decisions", json={**body, "decision": "auto_approve"}).status_code == 422
    assert client.post("/committee/decisions", json={**body, "card_record": "a" * 64}).status_code == 404
    assert client.get("/audit/committee/verify").json()["ok"]


def test_autonomous_orbit_is_refused(svc):
    svc.cfg = {**svc.cfg, "api": {**svc.cfg["api"], "orbit": 3}}
    with pytest.raises(RuntimeError, match="never autonomous"):
        APP.create_app(svc)


def test_bad_log_names_are_rejected(client):
    assert client.get("/audit/..%2Fetc/verify").status_code in (404, 422)
    assert client.get("/audit/bad$name/verify").status_code == 422


# ----------------------------------------------------------------------------- scheduler


def sched(tmp_path, jobs, runner, never=("sec",)):
    cfg = S.load_config()
    cfg["scheduler"] = {**cfg["scheduler"], "jobs": jobs, "never": list(never)}
    acfg = A.load_config()
    log = A.AuditLog("scheduler", directory=tmp_path / "audit", cfg=acfg, redactor=A.Redactor(acfg, secret_values={}))
    return SCH.Scheduler(cfg, state_path=tmp_path / "state.json", runner=runner, audit=log)


def test_scheduler_runs_due_jobs_in_order_and_respects_intervals(tmp_path):
    ran = []
    jobs = [{"name": "b", "args": ["build-events"], "every_hours": 24, "after": ["a"]},
            {"name": "a", "args": ["collect", "gdelt"], "every_hours": 24}]
    s = sched(tmp_path, jobs, lambda args: (ran.append(args) or 0, "done"))
    t0 = dt.datetime(2026, 12, 14, 8, tzinfo=dt.timezone.utc)
    assert [r["job"] for r in s.run(now=t0)] == ["a", "b"] and ran == [["collect", "gdelt"], ["build-events"]]
    assert s.run(now=t0 + dt.timedelta(hours=23)) == []
    assert len(s.run(now=t0 + dt.timedelta(hours=24))) == 2
    assert s.audit.verify().ok and s.audit.verify().n_records == 4
    assert not s.lock_path.exists()


def test_scheduler_skips_dependants_of_a_failed_job_and_retries_it(tmp_path):
    jobs = [{"name": "a", "args": ["collect", "macro"], "every_hours": 168},
            {"name": "b", "args": ["build-events"], "every_hours": 24, "after": ["a"]}]
    s = sched(tmp_path, jobs, lambda args: (1, "HTTP 429 - stopped") if "macro" in args else (0, "ok"))
    t0 = dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc)
    res = s.run(now=t0)
    assert [r["status"] for r in res] == ["failed", "skipped"] and "429" in res[0]["output_tail"][-1]
    assert set(s.due(t0 + dt.timedelta(hours=1))) == {"a", "b"}        # a failure is never recorded as success


def test_scheduler_refuses_sec_cycles_and_overlaps(tmp_path):
    with pytest.raises(SCH.SchedulerError, match="never scheduled"):
        sched(tmp_path, [{"name": "s", "args": ["collect", "sec"], "every_hours": 24}], None)
    with pytest.raises(SCH.SchedulerError, match="cycle"):
        sched(tmp_path, [{"name": "a", "args": ["x"], "every_hours": 1, "after": ["b"]},
                         {"name": "b", "args": ["y"], "every_hours": 1, "after": ["a"]}], None)
    s = sched(tmp_path, [{"name": "a", "args": ["x"], "every_hours": 1}], lambda a: (0, ""))
    s.lock_path.parent.mkdir(parents=True, exist_ok=True)
    s.lock_path.write_text("")
    with pytest.raises(SCH.SchedulerError, match="another scheduler run"):
        s.run()
    assert s.run(dry_run=True)[0]["status"] == "due (dry run)"


def test_shipped_schedule_is_valid_and_never_runs_sec():
    jobs = SCH.check_jobs(S.load_config())
    assert all("sec" not in j["args"] for j in jobs)
    assert [j["name"] for j in jobs].index("rebuild_events") == len(jobs) - 1


# ----------------------------------------------------------------------------- cockpit


def test_cockpit_builds_against_a_fake_api():
    pytest.importorskip("gradio")
    from scenariosense.serving.cockpit import build_cockpit

    ui = build_cockpit(lambda method, path, body=None: {})
    assert ui is not None
