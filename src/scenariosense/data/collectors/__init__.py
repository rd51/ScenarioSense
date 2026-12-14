"""US enforcement collectors (training domain) + FDIC failures (context only).

    python -m scenariosense collect fed occ fdic cfpb     ('sec' and 'occ_links' run only when named)

Politeness: one request at a time, a declared generic User-Agent, fixed delays. No collector bypasses a
block: a 403 / bot wall is reported as a failure, never worked around (no browser spoofing, no CAPTCHAs).
Each output lands in data/raw/ and is registered (sha256, rows, date) in data/raw/MANIFEST.json.
"""

from __future__ import annotations

import datetime as dt
import io
import re
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
from bs4 import BeautifulSoup

from ... import paths
from ...config import get_settings
from ...logging_utils import get_logger
from ..raw_import import register_raw

log = get_logger("data.collectors")

GENERIC_UA = "ScenarioSense-UAE/0.1 (academic research prototype; non-commercial)"


class CollectorBlocked(RuntimeError):
    """The source refused automated access. We do not work around it."""


def _session(ua: str = GENERIC_UA) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    return s


def _get(s: requests.Session, url: str, **kw) -> requests.Response:
    r = s.get(url, timeout=60, **kw)
    if r.status_code in (401, 403, 429):
        raise CollectorBlocked(f"{url} answered HTTP {r.status_code} to an automated client - not bypassed by design")
    r.raise_for_status()
    return r


def _save(df: pd.DataFrame, name: str, origin: str, note: str = "") -> dict:
    paths.RAW_DIR.mkdir(parents=True, exist_ok=True)
    f = paths.RAW_DIR / f"{name}.csv"
    df.to_csv(f, index=False, encoding="utf-8")
    entry = register_raw(name, f, origin=origin, method=f"collector:{name}",
                         collected_on=dt.date.today().isoformat(), note=note)
    log.info("collector %s: %d rows -> %s", name, len(df), f.name)
    return {"ok": True, "rows": int(len(df)), "file": f"data/raw/{f.name}", "sha256": entry["sha256"]}


# ----------------------------------------------------------------------------- Federal Reserve

FED_CSV = "https://www.federalreserve.gov/supervisionreg/files/enforcementactions.csv"


def collect_fed() -> dict:
    """Board of Governors enforcement actions - the site's own 'Download All (CSV)' file."""
    r = _get(_session(), FED_CSV)
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), dtype=str)
    expected = {"Effective Date", "Action", "Banking Organization", "Individual", "URL"}
    if not expected <= set(df.columns):
        raise RuntimeError(f"Fed CSV layout changed: columns are {list(df.columns)}")
    return _save(df, "fed_enforcement_actions", FED_CSV)


# ----------------------------------------------------------------------------- OCC

OCC_SEARCH = "https://apps.occ.gov/EASearch/Search"
OCC_CELLS = ["institution", "charter", "company", "individual", "city_state", "type", "amount", "start_date",
             "start_doc", "term_date", "term_doc", "docket", "subject_matters"]


def _occ_rows(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    if table is None:
        return []
    heads = " ".join(th.get_text(" ", strip=True) for th in table.select("thead th"))
    if "Party Subject to Action" not in heads or "Amount" not in heads:
        raise RuntimeError("OCC results table layout changed (header check failed) - re-inspect the page")
    rows = []
    for tr in table.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) != len(OCC_CELLS):
            raise RuntimeError(f"OCC row has {len(tds)} cells, expected {len(OCC_CELLS)} - layout changed")
        rec = {k: td.get_text(" ", strip=True) for k, td in zip(OCC_CELLS, tds)}
        amount_ok = re.match(r"^\$[\d,]+(\.\d+)?$", rec["amount"]) or rec["amount"] in ("", "N/A", "See Order")
        if not amount_ok or not re.match(r"^(\d{2}/\d{2}/\d{4})?$", rec["start_date"]):
            raise RuntimeError(f"OCC cell order changed (amount={rec['amount']!r}, start={rec['start_date']!r})")
        start_url = term_url = None
        for a in tr.find_all("a", href=True):
            txt = a.get_text(" ", strip=True)
            if rec["start_doc"] and txt == rec["start_doc"]:
                start_url = a["href"]
            elif rec["term_doc"] and txt == rec["term_doc"]:
                term_url = a["href"]
        rec["start_doc_url"], rec["term_doc_url"] = start_url, term_url
        rows.append(rec)
    return rows


def _get_retry(s: requests.Session, url: str, tries: int = 4, **kw) -> requests.Response:
    for k in range(tries):
        try:
            return s.get(url, **kw)
        except (requests.Timeout, requests.ConnectionError) as e:
            if k == tries - 1:
                raise
            wait = 15 * (k + 1)
            log.warning("%s: %s - retry %d/%d in %ds", url, type(e).__name__, k + 1, tries - 1, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


OCC_EXPORT = "https://apps.occ.gov/EASearch/Search/ExportToCsv"
OCC_EXPORT_COLS = ["Institution", "CharterNumber", "Company", "Individual", "Location", "TypeCode", "Type", "Amount",
                   "StartDate", "StartDocuments", "TerminationDate", "TerminationDocuments", "DocketNumber",
                   "SubjectMatters"]
OCC_LINKS = "occ_paged_scrape"


def collect_occ() -> dict:
    """OCC Enforcement Action Search - the site's own 'Save Result Set -> CSV (Excel)' export, all records.

    Stored byte-for-byte as data/raw/occ_enforcement_actions.csv. The export carries no document links; those come
    from the paged HTML scrape (collect_occ_links), which the adapter joins on the document number."""
    r = _get_retry(_session(), OCC_EXPORT, params={"q": ""}, timeout=(30, 300), allow_redirects=False)
    if r.status_code in (401, 403, 429):
        raise CollectorBlocked(f"OCC export answered HTTP {r.status_code} - not bypassed by design")
    if r.status_code != 200 or "csv" not in r.headers.get("Content-Type", ""):
        raise RuntimeError(f"OCC export failed: HTTP {r.status_code}, {r.headers.get('Content-Type')}, "
                           f"Location={r.headers.get('Location')}")
    df = pd.read_csv(io.BytesIO(r.content), dtype=str, keep_default_na=False)
    if list(df.columns) != OCC_EXPORT_COLS:
        raise RuntimeError(f"OCC export layout changed: columns are {list(df.columns)}")
    bad = pd.to_datetime(df["StartDate"], format="%m/%d/%Y", errors="coerce").isna().sum()
    if bad:
        raise RuntimeError(f"OCC export: {bad} unparseable StartDate values - inspect before using")
    paths.RAW_DIR.mkdir(parents=True, exist_ok=True)
    f = paths.RAW_DIR / "occ_enforcement_actions.csv"
    f.write_bytes(r.content)
    entry = register_raw("occ_enforcement_actions", f, origin=f"{OCC_EXPORT}?q=", method="collector:occ (site CSV export)",
                         collected_on=dt.date.today().isoformat(),
                         note=f"{len(df)} records; filename={r.headers.get('Content-Disposition', '')}")
    log.info("collector occ: %d rows -> %s", len(df), f.name)
    return {"ok": True, "rows": int(len(df)), "file": f"data/raw/{f.name}", "sha256": entry["sha256"]}


def collect_occ_links(page_size: int = 100, max_pages: int = 150, delay: float = 1.0) -> dict:
    """Paged HTML scrape of the same search, kept ONLY for its per-row document links (the export has none).

    The server times out or redirects to /EASearch/404.htm on deep pages (seen from page ~31 of 61). That is a
    server failure, not the end of the results, so a stop is recorded as partial - never as complete."""
    s = _session()
    rows: list[dict] = []
    stop_reason = "max_pages"
    for pg in range(1, max_pages + 1):
        try:
            r = _get_retry(s, OCC_SEARCH, params={"q": "", "pg": pg, "pgsz": page_size}, timeout=180,
                           allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError) as e:
            stop_reason = f"page {pg}: {type(e).__name__}"
            break
        if r.status_code in (401, 403, 429):
            raise CollectorBlocked(f"OCC answered HTTP {r.status_code} - not bypassed by design")
        if r.is_redirect:
            stop_reason = f"page {pg} redirected to {r.headers.get('Location')}"
            break
        r.raise_for_status()
        page = _occ_rows(r.text)
        rows.extend(page)
        if len(page) < page_size:
            stop_reason = "last page"
            break
        time.sleep(delay)
    partial = stop_reason != "last page"
    if partial:
        log.warning("OCC links scrape stopped early (%s): links cover %d rows only", stop_reason, len(rows))
    df = pd.DataFrame(rows, columns=[*OCC_CELLS, "start_doc_url", "term_doc_url"])
    out = _save(df, OCC_LINKS, OCC_SEARCH, note=f"{'PARTIAL - ' if partial else ''}{stop_reason}; links only")
    out["partial"] = partial
    return out


# ----------------------------------------------------------------------------- FDIC (context, not events)

FDIC_API = "https://api.fdic.gov/banks/failures"
FDIC_FIELDS = "NAME,CERT,FIN,FAILDATE,FAILYR,CITYST,PSTALP,COST,QBFASSET,QBFDEP,RESTYPE,RESTYPE1,SAVR,CHCLASS1"


def collect_fdic() -> dict:
    """FDIC BankFind failures. Bank failures are NOT enforcement events - stored as a context table."""
    r = _get(_session(), FDIC_API, params={"limit": 10000, "format": "json", "fields": FDIC_FIELDS})
    js = r.json()
    df = pd.json_normalize([d["data"] for d in js["data"]])
    total = js.get("meta", {}).get("total")
    if total is not None and int(total) != len(df):
        log.warning("FDIC: got %d of %s records", len(df), total)
    df["source_url"] = [f"{FDIC_API}?filters=FIN:{fin}&format=json" for fin in df.get("FIN", [""] * len(df))]
    out = _save(df, "fdic_failures", FDIC_API, note=f"meta.total={total}")
    ctx = df.copy()
    ctx["FAILDATE"] = pd.to_datetime(ctx["FAILDATE"], format="%m/%d/%Y", errors="coerce")
    for c in ("COST", "QBFASSET", "QBFDEP"):
        if c in ctx:
            ctx[c] = pd.to_numeric(ctx[c], errors="coerce")
    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ctx.to_parquet(paths.FDIC_FAILURES_PARQUET, index=False)
    return out


# ----------------------------------------------------------------------------- SEC

SEC_LR = "https://www.sec.gov/enforcement-litigation/litigation-releases"
SEC_MIN_INTERVAL = 0.125   # <= 8 requests/second: SEC fair access allows 10/s, so a 20% safety margin
SEC_MAX_TRIES = 6          # backoff 5, 10, 20, 40, 80 s (or the server's Retry-After) before giving up


class _Throttle:
    """Spaces requests at least `min_interval` seconds apart (one process, one request at a time)."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)
        self._last = time.monotonic()


def sec_user_agent() -> str:
    """SEC fair-access policy: declare who is asking. Built only from secrets/.env; never logged."""
    s = get_settings()
    return f"ScenarioSense-UAE-Research {s.require('SEC_CONTACT_NAME')} {s.require('SEC_CONTACT_EMAIL')}"


def _sec_cache_dir() -> Path:
    d = paths.RAW_DIR / "sec"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sec_fetch(s: requests.Session, throttle: _Throttle, page: int, refresh: bool = False) -> tuple[str, bool]:
    """Return (html, from_cache). Cached pages in data/raw/sec/ are never re-fetched unless refresh=True.
    429 / 5xx / time-outs back off and retry; 401/403 stop at once (a block is never worked around)."""
    cache = _sec_cache_dir() / f"litigation_releases_page_{page:04d}.html"
    if cache.exists() and not refresh:
        return cache.read_text(encoding="utf-8"), True
    err = ""
    for k in range(SEC_MAX_TRIES):
        throttle.wait()
        retry_after = None
        try:
            r = s.get(SEC_LR, params={"page": page}, timeout=60)
        except (requests.Timeout, requests.ConnectionError) as e:
            err = type(e).__name__
        else:
            if r.status_code == 200:
                cache.write_text(r.text, encoding="utf-8")
                return r.text, False
            if r.status_code in (401, 403):
                raise CollectorBlocked(f"SEC answered HTTP {r.status_code} on page {page} - stopped, not retried "
                                       "(check the declared User-Agent; a block is never worked around)")
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
            err = f"HTTP {r.status_code}"
            retry_after = r.headers.get("Retry-After")
        if k == SEC_MAX_TRIES - 1:
            break
        wait = float(retry_after) if (retry_after or "").isdigit() else 5.0 * 2 ** k
        log.warning("SEC page %d: %s - backing off %.0fs (try %d/%d)", page, err, wait, k + 1, SEC_MAX_TRIES)
        time.sleep(wait)
    raise RuntimeError(f"SEC page {page}: failed after {SEC_MAX_TRIES} tries ({err})")


def _sec_rows(html: str) -> list[dict]:
    """Parse one litigation-releases index page (layout checked in tests against a cached page)."""
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for tr in soup.select("table tbody tr"):
        c = tr.find_all("td")
        if len(c) < 2:
            continue
        a = c[1].find("a", href=True)
        txt = c[1].get_text(" ", strip=True)
        m = re.search(r"LR-\d+", tr.get_text(" ", strip=True))
        rows.append(dict(date=c[0].get_text(" ", strip=True),
                         respondents=(a.get_text(" ", strip=True) if a else txt),
                         release_no=m.group(0) if m else "",
                         release_url=requests.compat.urljoin(SEC_LR, a["href"]) if a else ""))
    return rows


def collect_sec(max_pages: int = 2000, refresh: bool = False) -> dict:
    """SEC litigation releases index, all pages. Needs SEC_CONTACT_NAME + SEC_CONTACT_EMAIL (fair-access UA).
    Pages are cached in data/raw/sec/; a rerun re-reads the cache and fetches only pages it does not have."""
    s = _session(ua=sec_user_agent())
    throttle = _Throttle(SEC_MIN_INTERVAL)
    rows: list[dict] = []
    fetched = cached = 0
    for p in range(max_pages):
        html, from_cache = _sec_fetch(s, throttle, p, refresh=refresh)
        cached += from_cache
        fetched += not from_cache
        page = _sec_rows(html)
        if not page:
            break
        rows.extend(page)
    df = pd.DataFrame(rows, columns=["date", "respondents", "release_no", "release_url"])
    dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    out = _save(df, "sec_litigation_releases", SEC_LR,
                note=f"{p} index pages ({fetched} fetched, {cached} from data/raw/sec cache); {dup} exact repeats dropped")
    out.update(pages=p, fetched=fetched, from_cache=cached, duplicates_dropped=dup)
    return out


# ----------------------------------------------------------------------------- CFPB

CFPB_ACTIONS = "https://www.consumerfinance.gov/enforcement/actions/"


def _cfpb_page(html: str) -> tuple[list[dict], int | None]:
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for art in soup.select("article.o-post-preview"):
        t = art.find("time")
        h = art.select_one(".o-post-preview__title a[href]")
        d = art.select_one(".o-post-preview__description")
        if h is None:
            continue
        rows.append(dict(date=(t.get("datetime") or "")[:10] if t else "",
                         title=h.get_text(" ", strip=True),
                         url=requests.compat.urljoin(CFPB_ACTIONS, h["href"]),
                         description=d.get_text(" ", strip=True) if d else ""))
    m = re.search(r"out of (\d+) total pages", soup.get_text(" "))
    return rows, (int(m.group(1)) if m else None)


def collect_cfpb(max_pages: int = 60, delay: float = 1.0) -> dict:
    """CFPB enforcement actions listing (25 per page; title, filing date, one-line description, link).

    The site answered 403 to bare curl on 9 Dec 2026 but serves this declared User-Agent normally. If it
    starts refusing, CollectorBlocked is raised and nothing is worked around."""
    s = _session()
    rows: list[dict] = []
    total_pages = None
    for p in range(1, max_pages + 1):
        page, tp = _cfpb_page(_get(s, CFPB_ACTIONS, params={"page": p}).text)
        total_pages = total_pages or tp
        if not page:
            break
        rows.extend(page)
        if total_pages and p >= total_pages:
            break
        time.sleep(delay)
    df = pd.DataFrame(rows).drop_duplicates()
    return _save(df, "cfpb_enforcement_actions", CFPB_ACTIONS, note=f"total_pages={total_pages}")


COLLECTORS: dict[str, Callable[[], dict]] = {
    "fed": collect_fed, "occ": collect_occ, "occ_links": collect_occ_links, "fdic": collect_fdic, "sec": collect_sec,
    "cfpb": collect_cfpb,
}

from .macro import MACRO_COLLECTORS  # noqa: E402  (macro imports the helpers defined above)

from .news import NEWS_COLLECTORS  # noqa: E402
from .adgm import collect_adgm  # noqa: E402

COLLECTORS["adgm"] = collect_adgm
from .gdelt_bulk import collect_gdelt_bulk  # noqa: E402

COLLECTORS["gdelt_bulk"] = collect_gdelt_bulk

COLLECTORS.update(MACRO_COLLECTORS)
COLLECTORS.update(NEWS_COLLECTORS)
GROUPS: dict[str, list[str]] = {"macro": list(MACRO_COLLECTORS)}


def run_collectors(names: list[str], refresh: bool = False) -> dict[str, dict]:
    out: dict[str, dict] = {}
    names = [m for n in names for m in GROUPS.get(n, [n])]
    for n in names:
        fn = COLLECTORS.get(n)
        if fn is None:
            out[n] = {"ok": False, "error": f"unknown collector (have {sorted(COLLECTORS)})"}
            continue
        try:
            out[n] = fn(refresh=refresh) if n in ("sec", "gdelt") else fn()
        except Exception as e:  # report every failure honestly; keep going
            log.error("collector %s failed: %s: %s", n, type(e).__name__, e)
            out[n] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return out
