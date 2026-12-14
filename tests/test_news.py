"""GDELT news collector: fixed queries, politeness (spacing, backoff, stop rule), caching, source URLs."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from scenariosense.data.collectors import news

TIMELINE = {"timeline": [{"series": "Article Count", "data": [
    {"date": "20261207T000000Z", "value": 2, "norm": 2896}, {"date": "20261208T000000Z", "value": 0, "norm": 3965}]}]}
ARTICLES = {"articles": [{"url": "https://example.ae/a1", "title": "Exchange house fined", "seendate": "20261208T101500Z",
                          "domain": "example.ae", "language": "English", "sourcecountry": "United Arab Emirates"},
                         {"title": "no url - dropped"}]}


class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text, self.headers = status, payload, text, {}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    def __init__(self, responder):
        self.responder, self.calls = responder, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params or {}))
        return self.responder(params)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Cache and outputs go to a temp dir; nothing touches data/raw."""
    saved = {}
    monkeypatch.setattr(news, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(news, "_save", lambda df, name, origin, note="": saved.update({name: df}) or {"ok": True,
                                                                                                    "rows": len(df)})
    return tmp_path, saved


def ok_responder(params):
    return FakeResp(200, TIMELINE if params["mode"] == "timelinevolraw" else ARTICLES)


def test_queries_are_versioned_unique_and_do_not_hardcode_country():
    spec = news.load_queries()
    ids = [q["id"] for q in spec["queries"]]
    assert spec["version"] >= 1 and spec["window"] == "3m" and len(ids) == len(set(ids))
    assert all("sourcecountry" not in q["query"] for q in spec["queries"])


def test_request_params_add_country_window_and_limits():
    spec = news.load_queries()
    q = spec["queries"][0]
    tl = news.request_params(spec, q, "timelinevolraw")
    al = news.request_params(spec, q, "artlist")
    assert tl["query"].endswith("sourcecountry:unitedarabemirates") and tl["timespan"] == "3m"
    assert al["maxrecords"] == "250" and "timelinesmooth" not in al


def test_rows_carry_source_urls_and_iso_dates():
    t = news.timeline_rows(TIMELINE, "q", "https://api.gdeltproject.org/x", "20261212")
    assert t[0]["date"] == "2026-12-07T00:00:00+00:00" and t[0]["articles"] == 2 and t[0]["source_url"].startswith("https://")
    a = news.article_rows(ARTICLES, "q", "20261212")
    assert len(a) == 1 and a[0]["source_url"] == "https://example.ae/a1"


def test_collect_caches_and_a_same_day_rerun_fetches_nothing(sandbox):
    tmp, saved = sandbox
    s = FakeSession(ok_responder)
    day = dt.date(2026, 12, 12)
    r1 = news.collect_gdelt(session=s, sleep=lambda _: None, today=day)
    n_q = len(news.load_queries()["queries"])
    assert r1["ok"] and r1["fetched"] == 2 * n_q and len(s.calls) == 2 * n_q
    r2 = news.collect_gdelt(session=s, sleep=lambda _: None, today=day)
    assert r2["fetched"] == 0 and r2["from_cache"] == 2 * n_q and len(s.calls) == 2 * n_q
    cached = json.loads(next(tmp.glob("*_timelinevolraw_20261212.json")).read_text(encoding="utf-8"))
    assert cached["request_url"].startswith(news.GDELT_DOC)
    assert set(saved) == {"news_gdelt_timeline", "news_gdelt_articles"}


def test_throttle_spaces_requests():
    waits, now = [], [100.0]
    th = news._Throttle(6.0, sleep=waits.append, clock=lambda: now[0])
    th.wait()
    now[0] += 1.5
    th.wait()
    assert waits == [4.5]


def test_429_backs_off_then_stops_after_two_failed_requests(sandbox):
    waits = []
    s = FakeSession(lambda p: FakeResp(429, text="Please limit requests to one every 5 seconds"))
    r = news.collect_gdelt(session=s, sleep=waits.append, today=dt.date(2026, 12, 12))
    assert not r["ok"] and r["fetched"] == 0
    assert len(s.calls) == 2 * news.TRIES                       # only two requests were attempted
    lr = news.last_run()                                        # the failed run is recorded, not hidden
    assert lr["fetched"] == 0 and lr["failed"] == len(r["failed"]) and "429" in lr["first_error"]
    assert [w for w in waits if w >= news.BASE_WAIT][:4] == [60, 120, 240, 480]
    assert sum("skipped" in v for v in r["failed"].values()) == len(r["failed"]) - 2


def test_non_json_answer_is_reported_not_crashed(sandbox):
    s = FakeSession(lambda p: FakeResp(200, None, text="Your search contained a keyword that was too short"))
    r = news.collect_gdelt(session=s, sleep=lambda _: None, today=dt.date(2026, 12, 12))
    assert not r["ok"] and any("non-JSON" in v for v in r["failed"].values())
