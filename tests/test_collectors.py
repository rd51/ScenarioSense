"""SEC collector behaviour: declared User-Agent, throttle, cache, backoff. No network access in these tests."""

import time

import pytest
import requests

from scenariosense import paths
from scenariosense.config import MissingSettingError
from scenariosense.data import collectors as col


@pytest.fixture
def fake_settings(monkeypatch, clean_env):
    def make(**kw):
        s = clean_env(_env_file=None, **kw)
        monkeypatch.setattr(col, "get_settings", lambda: s)
        return s
    return make


def test_sec_user_agent_format(fake_settings):
    fake_settings(SEC_CONTACT_NAME="Jane Doe", SEC_CONTACT_EMAIL="jane@example.org")
    assert col.sec_user_agent() == "ScenarioSense-UAE-Research Jane Doe jane@example.org"


def test_sec_user_agent_needs_name_and_email(fake_settings):
    fake_settings(SEC_CONTACT_EMAIL="jane@example.org")
    with pytest.raises(MissingSettingError, match="SEC_CONTACT_NAME"):
        col.sec_user_agent()


def test_throttle_stays_under_ten_per_second():
    assert col.SEC_MIN_INTERVAL >= 0.1 * 1.2  # at least a 20% margin under SEC's 10 requests/second
    th = col._Throttle(col.SEC_MIN_INTERVAL)
    t0 = time.monotonic()
    for _ in range(9):
        th.wait()
    assert time.monotonic() - t0 >= 8 * col.SEC_MIN_INTERVAL * 0.95


class _Resp:
    def __init__(self, code, text="<html></html>", headers=None):
        self.status_code, self.text, self.headers = code, text, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class _Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    def get(self, *a, **kw):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "RAW_DIR", tmp_path)
    sleeps: list[float] = []
    monkeypatch.setattr(col.time, "sleep", lambda s: sleeps.append(s))
    return tmp_path, sleeps


def test_cached_page_is_not_refetched(sandbox):
    raw, _ = sandbox
    (raw / "sec").mkdir()
    (raw / "sec" / "litigation_releases_page_0003.html").write_text("<p>cached</p>", encoding="utf-8")
    s = _Session([])
    html, from_cache = col._sec_fetch(s, col._Throttle(0), 3)
    assert from_cache and html == "<p>cached</p>" and s.calls == 0


def test_backoff_then_success_and_cache_written(sandbox):
    raw, sleeps = sandbox
    s = _Session([_Resp(503), requests.Timeout(), _Resp(429, headers={"Retry-After": "30"}), _Resp(200, "<ok/>")])
    html, from_cache = col._sec_fetch(s, col._Throttle(0), 0)
    assert html == "<ok/>" and not from_cache and s.calls == 4
    assert [x for x in sleeps if x >= 1] == [5.0, 10.0, 30.0]  # exponential, then the server's Retry-After
    assert (raw / "sec" / "litigation_releases_page_0000.html").read_text(encoding="utf-8") == "<ok/>"


def test_forbidden_stops_without_retry(sandbox):
    s = _Session([_Resp(403), _Resp(200)])
    with pytest.raises(col.CollectorBlocked):
        col._sec_fetch(s, col._Throttle(0), 0)
    assert s.calls == 1


def test_gives_up_after_max_tries(sandbox):
    s = _Session([_Resp(503)] * col.SEC_MAX_TRIES)
    with pytest.raises(RuntimeError, match="failed after"):
        col._sec_fetch(s, col._Throttle(0), 0)
    assert s.calls == col.SEC_MAX_TRIES


def test_parser_reads_cached_real_page():
    page = paths.RAW_DIR / "sec" / "litigation_releases_page_0000.html"
    if not page.exists():
        pytest.skip("no cached SEC page - run `python -m scenariosense collect sec`")
    rows = col._sec_rows(page.read_text(encoding="utf-8"))
    assert len(rows) == 100
    assert all(r["release_no"].startswith("LR-") for r in rows)
    assert all(r["release_url"].startswith("https://www.sec.gov/") for r in rows)
