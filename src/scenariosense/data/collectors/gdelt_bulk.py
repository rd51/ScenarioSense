"""GDELT 1.0 daily event files -> daily GCC news-event aggregates (the route around the DOC API's HTTP 429).

    python -m scenariosense collect gdelt_bulk --start 2024-01-01 --end 2024-01-31

The DOC 2.0 API has refused this machine with HTTP 429 since 12 Dec 2026, even to single requests. The bulk file
server (data.gdeltproject.org) is a different service, intended for downloads. One file per day (~4 MB zipped):
each is streamed, reduced to one row per (day, GCC country) and discarded - no raw article rows are stored.

Day = DATEADDED (when GDELT saw the event), not the event's own date, so a feature for day t never uses anything
published after t (no look-ahead for Kind-2). Countries are FIPS codes of the event location (ActionGeo).
Every output row carries the URL of the file it was computed from. Rerunning skips days already in the output.
"""

from __future__ import annotations

import datetime as dt
import io
import time
import zipfile

import pandas as pd
import requests

from ... import paths
from . import GENERIC_UA, CollectorBlocked, _save

BASE = "http://data.gdeltproject.org/events/{d}.export.CSV.zip"
GCC_FIPS = {"AE": "ARE", "SA": "SAU", "QA": "QAT", "KU": "KWT", "BA": "BHR", "MU": "OMN"}
OUT_NAME = "news_gdelt_events_daily"
# GDELT 1.0 event columns used (0-based, tab-separated, no header; 58 columns since 2013-04-01)
COLS = {12: "a1_type", 22: "a2_type", 28: "root", 29: "quad", 30: "goldstein", 31: "mentions", 33: "articles",
        34: "tone", 51: "geo", 56: "added"}
OUT_COLS = ["date", "country_fips", "country_iso3", "n_events", "n_mentions", "n_articles", "tone_mean_w",
            "goldstein_mean", "share_material_conflict", "n_reduce_relations", "n_coerce", "n_business_actor",
            "source_url"]


def aggregate(raw: pd.DataFrame, url: str) -> pd.DataFrame:
    """One row per (DATEADDED day, GCC country). Tone is article-weighted; shares are over events."""
    df = raw[raw["geo"].isin(GCC_FIPS)].copy()
    for c in ("quad", "goldstein", "mentions", "articles", "tone"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["root"] = df["root"].astype(str).str.zfill(2)
    df["bus"] = (df["a1_type"].astype(str).str.startswith("BUS") | df["a2_type"].astype(str).str.startswith("BUS"))
    rows = []
    for (day, geo), g in df.groupby(["added", "geo"]):
        w = g["articles"].fillna(0)
        rows.append({"date": pd.to_datetime(str(day), format="%Y%m%d").date().isoformat(), "country_fips": geo,
                     "country_iso3": GCC_FIPS[geo], "n_events": len(g), "n_mentions": int(g["mentions"].sum()),
                     "n_articles": int(g["articles"].sum()),
                     "tone_mean_w": float((g["tone"] * w).sum() / w.sum()) if w.sum() else None,
                     "goldstein_mean": float(g["goldstein"].mean()),
                     "share_material_conflict": float((g["quad"] == 4).mean()),
                     "n_reduce_relations": int((g["root"] == "16").sum()), "n_coerce": int((g["root"] == "17").sum()),
                     "n_business_actor": int(g["bus"].sum()), "source_url": url})
    return pd.DataFrame(rows, columns=OUT_COLS)


def _read(content: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    with z.open(z.namelist()[0]) as f:
        return pd.read_csv(f, sep="\t", header=None, usecols=list(COLS), dtype=str, quoting=3,
                           on_bad_lines="skip").rename(columns=COLS)


def _get_with_retry(s, url: str, sleep, tries: int = 4):
    """Time-outs and dropped connections are retried (30, 60, 120 s); HTTP refusals are not (see caller)."""
    for k in range(tries):
        try:
            return s.get(url, timeout=120)
        except (requests.Timeout, requests.ConnectionError):
            if k == tries - 1:
                raise
            sleep(30 * 2 ** k)


def collect_gdelt_bulk(start: str = "2024-01-01", end: str | None = None, delay: float = 1.0,
                       session=None, sleep=time.sleep) -> dict:
    out_f = paths.RAW_DIR / f"{OUT_NAME}.csv"
    have = pd.read_csv(out_f, dtype=str) if out_f.exists() else pd.DataFrame(columns=OUT_COLS)
    done_urls = set(have["source_url"])
    end_d = dt.date.fromisoformat(end) if end else dt.date.today() - dt.timedelta(days=1)
    days = pd.date_range(start, end_d, freq="D")
    s = session or requests.Session()
    s.headers.update({"User-Agent": GENERIC_UA})
    frames, fetched, missing = ([have] if len(have) else []), 0, []
    for k, d in enumerate(days):
        url = BASE.format(d=d.strftime("%Y%m%d"))
        if url in done_urls:
            continue
        if fetched:
            sleep(delay)
        r = _get_with_retry(s, url, sleep)
        if r.status_code in (401, 403, 429):
            raise CollectorBlocked(f"GDELT file server answered HTTP {r.status_code} - stopped, not worked around")
        if r.status_code == 404:
            missing.append(d.date().isoformat())
            continue
        r.raise_for_status()
        frames.append(aggregate(_read(r.content), url))
        fetched += 1
        if fetched % 30 == 0:                      # checkpoint so a long run can be interrupted safely
            _save(pd.concat(frames, ignore_index=True), OUT_NAME, BASE.format(d="YYYYMMDD"),
                  note=f"checkpoint at {d.date()}")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "country_fips", "source_url"])
    df = df.sort_values(["date", "country_fips"])
    out = _save(df, OUT_NAME, BASE.format(d="YYYYMMDD"),
                note=f"GDELT 1.0 daily event files, GCC aggregates by DATEADDED; {start}..{end_d}; "
                     f"{len(missing)} days absent on the server")
    out.update(files_fetched=fetched, days_missing_on_server=missing[:20], n_days_missing=len(missing))
    return out
