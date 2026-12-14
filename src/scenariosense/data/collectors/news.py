"""GDELT DOC 2.0 collector for the News & Early Warning sensor (S1).

    python -m scenariosense collect gdelt

For each query in config/gdelt_queries.yaml it fetches (a) a raw daily article-count timeline and (b) the article
list (<= 250) for the API's rolling 3-month window, restricted to UAE-based outlets. Every response is cached as-is
in data/raw/news/gdelt/<query>_<mode>_<YYYYMMDD>.json, so a same-day rerun fetches nothing and runs on different
days accumulate history. The cached responses are then flattened into data/raw/news_gdelt_timeline.csv and
data/raw/news_gdelt_articles.csv; every row carries a source_url (the API request, or the article itself).

News rows are candidate signals only - never a source for any number on a scenario card.
Politeness: >= 6 s between requests; on HTTP 429 the collector waits 60, 120, 240, 480 s before giving up on that
request, and a query that still fails is reported, not worked around.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from urllib.parse import urlencode

import pandas as pd
import requests
import yaml

from ... import paths
from ...logging_utils import get_logger
from . import _save, _session
from .macro import _fetch

log = get_logger("data.collectors.news")

GDELT_DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERIES_YAML = paths.CONFIG_DIR / "gdelt_queries.yaml"
MIN_INTERVAL = 6.0       # GDELT asks for at most one request every 5 seconds
BASE_WAIT = 60.0         # 429 backoff: 60, 120, 240, 480 s
TRIES = 5
STOP_AFTER = 2         # consecutive failed requests before the rest of the run is skipped


def load_queries(path=None) -> dict:
    spec = yaml.safe_load((path or QUERIES_YAML).read_text(encoding="utf-8"))
    ids = [q["id"] for q in spec["queries"]]
    if len(ids) != len(set(ids)):
        raise ValueError("config/gdelt_queries.yaml: duplicate query ids")
    for q in spec["queries"]:
        if not q.get("query") or "sourcecountry" in q["query"]:
            raise ValueError(f"{q['id']}: query must be set and must not hard-code sourcecountry (it is added)")
    return spec


def _cache_dir():
    d = paths.RAW_DIR / "news" / "gdelt"
    d.mkdir(parents=True, exist_ok=True)
    return d


def request_params(spec: dict, q: dict, mode: str) -> dict:
    p = {"query": f"{q['query']} sourcecountry:{spec['source_country']}", "mode": mode, "format": "json",
         "timespan": spec["window"]}
    if mode == "artlist":
        p |= {"maxrecords": str(spec["max_records"]), "sort": "datedesc"}
    else:
        p |= {"timelinesmooth": "0"}
    return p


def request_url(params: dict) -> str:
    """The exact public request (no key exists for GDELT) - stored as source_url so any row can be re-fetched."""
    return f"{GDELT_DOC}?{urlencode(params)}"


def _gdelt_date(s: str) -> str:
    """'20261207T110000Z' or '20261207T110000Z'-like -> ISO timestamp (UTC)."""
    return dt.datetime.strptime(s[:15], "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc).isoformat()


def timeline_rows(payload: dict, query_id: str, url: str, retrieved_on: str) -> list[dict]:
    rows = []
    for series in payload.get("timeline", []):
        for d in series.get("data", []):
            rows.append({"date": _gdelt_date(d["date"]), "query_id": query_id, "articles": int(d.get("value", 0)),
                         "all_articles_monitored": d.get("norm"), "retrieved_on": retrieved_on, "source_url": url})
    return rows


def article_rows(payload: dict, query_id: str, retrieved_on: str) -> list[dict]:
    return [{"seendate": _gdelt_date(a["seendate"]) if a.get("seendate") else None, "query_id": query_id,
             "title": a.get("title"), "domain": a.get("domain"), "language": a.get("language"),
             "sourcecountry": a.get("sourcecountry"), "retrieved_on": retrieved_on, "source_url": a.get("url")}
            for a in payload.get("articles", []) if a.get("url")]


class _Throttle:
    def __init__(self, interval: float, sleep=time.sleep, clock=time.monotonic):
        self.interval, self.sleep, self.clock, self.last = interval, sleep, clock, None

    def wait(self):
        if self.last is not None:
            gap = self.interval - (self.clock() - self.last)
            if gap > 0:
                self.sleep(gap)
        self.last = self.clock()


def collect_gdelt(session: requests.Session | None = None, sleep=time.sleep, today: dt.date | None = None,
                  refresh: bool = False) -> dict:
    spec = load_queries()
    s = session or _session()
    day = (today or dt.date.today()).strftime("%Y%m%d")
    throttle = _Throttle(MIN_INTERVAL, sleep=sleep)
    fetched, cached, failed, in_a_row = 0, 0, {}, 0
    for q in spec["queries"]:
        for mode in ("timelinevolraw", "artlist"):
            f = _cache_dir() / f"{q['id']}_{mode}_{day}.json"
            if f.exists() and not refresh:
                cached += 1
                continue
            if in_a_row >= STOP_AFTER:
                failed[f"{q['id']}/{mode}"] = f"skipped: {STOP_AFTER} requests in a row failed (GDELT throttling?)"
                continue
            params = request_params(spec, q, mode)
            throttle.wait()
            try:
                r = _fetch(s, GDELT_DOC, params, tries=TRIES, timeout=120, sleep=sleep, base_wait=BASE_WAIT)
                payload = r.json()
            except ValueError:
                failed[f"{q['id']}/{mode}"] = f"non-JSON answer: {r.text[:120]!r}"
                in_a_row += 1
                continue
            except Exception as e:  # report and continue with the next query
                failed[f"{q['id']}/{mode}"] = f"{type(e).__name__}: {e}"
                in_a_row += 1
                continue
            in_a_row = 0
            f.write_text(json.dumps({"request_url": request_url(params), "query_id": q["id"], "mode": mode,
                                     "retrieved_on": day, "response": payload}), encoding="utf-8")
            fetched += 1
    res = flatten_cache()
    ok = not failed
    if failed:
        log.error("gdelt: %d request(s) failed: %s", len(failed), failed)
    log_run({"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "fetched": fetched,
             "from_cache": cached, "failed": len(failed), "first_error": next(iter(failed.values()), None)})
    return {"ok": ok, "fetched": fetched, "from_cache": cached, "failed": failed, **res}


def log_run(record: dict) -> None:
    """Append one line per run (including failed runs) so the data card can report the last attempt."""
    with open(_cache_dir() / "_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def last_run() -> dict | None:
    f = _cache_dir() / "_runs.jsonl"
    if not f.exists():
        return None
    lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return json.loads(lines[-1]) if lines else None


def flatten_cache() -> dict:
    """Rebuild the two CSVs from every cached response (latest retrieval wins for a repeated date/article)."""
    tl, arts = [], []
    for f in sorted(_cache_dir().glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        if c["mode"] == "timelinevolraw":
            tl += timeline_rows(c["response"], c["query_id"], c["request_url"], c["retrieved_on"])
        else:
            arts += article_rows(c["response"], c["query_id"], c["retrieved_on"])
    out = {}
    if tl:
        t = pd.DataFrame(tl).sort_values("retrieved_on").drop_duplicates(["query_id", "date"], keep="last")
        out["timeline"] = _save(t.sort_values(["query_id", "date"]), "news_gdelt_timeline", GDELT_DOC,
                                note="GDELT DOC 2.0 timelinevolraw, UAE-based outlets; candidate signals only")
    if arts:
        a = pd.DataFrame(arts).sort_values("retrieved_on").drop_duplicates(["query_id", "source_url"], keep="last")
        out["articles"] = _save(a.sort_values(["query_id", "seendate"]), "news_gdelt_articles", GDELT_DOC,
                                note="GDELT DOC 2.0 artlist (<= 250 per query per run); candidate signals only")
    return out


NEWS_COLLECTORS = {"gdelt": collect_gdelt}
