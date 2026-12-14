"""Macro / geopolitical covariate collectors (S1): FRED, EIA, Caldara-Iacoviello GPR, NY Fed, IMF.

    python -m scenariosense collect macro            (= fred eia gpr nyfed imf)

The series list is config/covariates.yaml (versioned; each entry names the document that asks for it). Each source
lands in data/raw/macro_<source>.csv as a long table (date, series_id, value, ..., source_url) and is registered in
data/raw/MANIFEST.json; downloaded spreadsheets are kept as-is in data/raw/macro_files/.

Keys (FRED_API_KEY, EIA_API_KEY) are read from secrets/.env and sent only as request parameters: no stored row,
URL, log line or error message contains them. Every stored row's source_url is the series' public page.
Values are the latest vintage published today; real_time: false in the spec marks series that were assigned or
revised after the fact (see covariates.yaml).
"""

from __future__ import annotations

import datetime as dt
import io
import time
from typing import Any

import pandas as pd
import requests
import yaml

from ... import paths
from ...config import get_settings
from ...logging_utils import get_logger
from ..raw_import import register_raw
from . import GENERIC_UA, CollectorBlocked, _save, _session

log = get_logger("data.collectors.macro")

COVARIATES_YAML = paths.CONFIG_DIR / "covariates.yaml"
SOURCES = ("fred", "eia", "gpr_monthly", "gpr_daily", "nyfed", "imf")
LAGS = ("daily_1d", "weekly_7d", "eia_7d", "month_end_plus_1m", "nyfed_12m", "imf_annual")
FRED_OBS = "https://api.stlouisfed.org/fred/series/observations"
EIA_SPOT = "https://api.eia.gov/v2/petroleum/pri/spt/data/"
GPR_MONTHLY_XLS = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"
GPR_DAILY_XLS = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
NYFED_XLS = "https://www.newyorkfed.org/medialibrary/media/research/capital_markets/allmonth.xls"
IMF_DATAMAPPER = "https://www.imf.org/external/datamapper/api/v1"
PAUSE = 1.0          # seconds between requests to the same host
MAX_TRIES = 5        # backoff 5, 10, 20, 40 s (or Retry-After) on 429 / 5xx / timeouts


# ----------------------------------------------------------------------------- spec

def load_covariate_spec(path=None) -> dict:
    spec = yaml.safe_load((path or COVARIATES_YAML).read_text(encoding="utf-8"))
    seen, problems = set(), []
    for s in spec.get("series", []):
        sid = s.get("id")
        for f in ("id", "source", "frequency", "lag", "real_time", "name", "used_for", "requested_by", "page_url"):
            if f not in s:
                problems.append(f"{sid}: missing {f}")
        if sid in seen:
            problems.append(f"duplicate id {sid}")
        seen.add(sid)
        if s.get("source") not in SOURCES:
            problems.append(f"{sid}: unknown source {s.get('source')!r}")
        if s.get("lag") not in LAGS:
            problems.append(f"{sid}: unknown lag {s.get('lag')!r}")
        if not str(s.get("page_url", "")).startswith("https://"):
            problems.append(f"{sid}: page_url must be https")
        if not isinstance(s.get("real_time"), bool):
            problems.append(f"{sid}: real_time must be true/false")
        if s.get("source") == "imf" and not s.get("countries"):
            problems.append(f"{sid}: imf series need countries")
    if problems:
        raise ValueError("config/covariates.yaml invalid:\n  - " + "\n  - ".join(problems))
    return spec


def _series(source: str, spec: dict | None = None) -> list[dict]:
    return [s for s in (spec or load_covariate_spec())["series"] if s["source"] == source]


# ----------------------------------------------------------------------------- polite fetch, secrets masked

def _mask(text: str, secrets: tuple[str, ...]) -> str:
    for sec in secrets:
        if sec:
            text = text.replace(sec, "<redacted>")
    return text


def _fetch(s: requests.Session, url: str, params: dict | None = None, secrets: tuple[str, ...] = (),
           tries: int = MAX_TRIES, timeout: float = 90, sleep=time.sleep, base_wait: float = 5) -> requests.Response:
    """GET with backoff on 429/5xx/timeouts. 401/403 -> CollectorBlocked (not bypassed). Messages never hold keys:
    the URL is logged without its query string and any response text is masked."""
    last = ""
    for k in range(tries):
        retry_after = None
        try:
            r = s.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = type(e).__name__
        else:
            if r.status_code == 200:
                return r
            if r.status_code in (401, 403):
                raise CollectorBlocked(f"{url} answered HTTP {r.status_code} - check the key; not bypassed")
            if r.status_code in (400, 404):
                raise RuntimeError(_mask(f"{url} answered HTTP {r.status_code}: {r.text[:200]}", secrets))
            last = f"HTTP {r.status_code}"
            retry_after = r.headers.get("Retry-After")
        if k == tries - 1:
            break
        wait = float(retry_after) if (retry_after or "").isdigit() else base_wait * 2 ** k
        log.warning("%s: %s - retry %d/%d in %.0fs", url, last, k + 1, tries - 1, wait)
        sleep(wait)
    raise RuntimeError(f"{url}: failed after {tries} tries ({last})")


def _today() -> str:
    return dt.date.today().isoformat()


def _keep_file(content: bytes, fname: str, origin: str, note: str) -> dict:
    """Store a downloaded spreadsheet unchanged and register its sha256 (provenance of the parsed rows)."""
    d = paths.RAW_DIR / "macro_files"
    d.mkdir(parents=True, exist_ok=True)
    f = d / fname
    f.write_bytes(content)
    return register_raw(f"macro_files/{fname}", f, origin=origin, method="collector:macro (file as downloaded)",
                        collected_on=_today(), note=note)


# ----------------------------------------------------------------------------- FRED

def _fred_rows(payload: dict, spec: dict) -> pd.DataFrame:
    obs = pd.DataFrame(payload.get("observations", []))
    if obs.empty:
        return pd.DataFrame(columns=["date", "series_id", "value", "source", "source_url"])
    obs["value"] = pd.to_numeric(obs["value"].replace(".", pd.NA), errors="coerce")
    obs = obs.dropna(subset=["value"])
    return pd.DataFrame({"date": obs["date"], "series_id": spec["id"], "value": obs["value"],
                         "source": "FRED", "source_url": spec["page_url"]})


def collect_fred(session: requests.Session | None = None, sleep=time.sleep) -> dict:
    key = get_settings().require("FRED_API_KEY")
    s = session or _session()
    frames, counts = [], {}
    for sp in _series("fred"):
        r = _fetch(s, FRED_OBS, {"series_id": sp["id"], "api_key": key, "file_type": "json"}, secrets=(key,),
                   sleep=sleep)
        df = _fred_rows(r.json(), sp)
        frames.append(df)
        counts[sp["id"]] = int(len(df))
        sleep(PAUSE)
    out = pd.concat(frames, ignore_index=True)
    res = _save(out, "macro_fred", "https://fred.stlouisfed.org (FRED API, series/observations)",
                note=f"latest vintage as of {_today()}; rows per series {counts}")
    return {**res, "series": counts}


# ----------------------------------------------------------------------------- EIA

def _eia_rows(data: list[dict], spec: dict) -> pd.DataFrame:
    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame(columns=["date", "series_id", "value", "units", "source", "source_url"])
    return pd.DataFrame({"date": df["period"], "series_id": spec["id"],
                         "value": pd.to_numeric(df["value"], errors="coerce"), "units": df.get("units"),
                         "source": "EIA", "source_url": spec["page_url"]}).dropna(subset=["value"])


def collect_eia(session: requests.Session | None = None, sleep=time.sleep, page: int = 5000) -> dict:
    key = get_settings().require("EIA_API_KEY")
    s = session or _session()
    frames, counts = [], {}
    for sp in _series("eia"):
        offset, rows = 0, []
        while True:
            r = _fetch(s, EIA_SPOT, {"api_key": key, "frequency": "daily", "data[0]": "value",
                                     "facets[series][]": sp["id"], "sort[0][column]": "period",
                                     "sort[0][direction]": "asc", "offset": offset, "length": page},
                       secrets=(key,), sleep=sleep)
            resp = r.json()["response"]
            batch = resp.get("data", [])
            rows += batch
            total = int(resp.get("total") or 0)
            offset += len(batch)
            sleep(PAUSE)
            if not batch or offset >= total:
                break
        df = _eia_rows(rows, sp)
        if total and len(rows) != total:
            raise RuntimeError(f"EIA {sp['id']}: got {len(rows)} of {total} rows")
        frames.append(df)
        counts[sp["id"]] = int(len(df))
    out = pd.concat(frames, ignore_index=True)
    res = _save(out, "macro_eia", "https://www.eia.gov/opendata (API v2, petroleum/pri/spt)",
                note=f"daily spot prices; rows per series {counts}")
    return {**res, "series": counts}


# ----------------------------------------------------------------------------- Caldara-Iacoviello GPR

def _gpr_monthly_rows(xls: bytes, specs: list[dict]) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(xls))
    missing = [sp["id"] for sp in specs if sp["id"] not in raw.columns]
    if "month" not in raw.columns or missing:
        raise RuntimeError(f"GPR monthly layout changed: month column present={'month' in raw.columns}, "
                           f"missing series {missing}")
    raw["date"] = pd.to_datetime(raw["month"]).dt.date.astype(str)
    out = []
    for sp in specs:
        d = raw[["date", sp["id"]]].rename(columns={sp["id"]: "value"}).dropna(subset=["value"])
        out.append(d.assign(series_id=sp["id"], source="Caldara-Iacoviello GPR", source_url=sp["page_url"]))
    return pd.concat(out, ignore_index=True)[["date", "series_id", "value", "source", "source_url"]]


def _gpr_daily_rows(xls: bytes, specs: list[dict]) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(xls))
    missing = [sp["id"] for sp in specs if sp["id"] not in raw.columns]
    if "DAY" not in raw.columns or missing:
        raise RuntimeError(f"GPR daily layout changed: DAY present={'DAY' in raw.columns}, missing {missing}")
    raw = raw.dropna(subset=["DAY"])
    raw["date"] = pd.to_datetime(raw["DAY"].astype(int).astype(str), format="%Y%m%d").dt.date.astype(str)
    out = []
    for sp in specs:
        d = raw[["date", sp["id"]]].rename(columns={sp["id"]: "value"}).dropna(subset=["value"])
        out.append(d.assign(series_id=sp["id"], source="Caldara-Iacoviello GPR (daily)", source_url=sp["page_url"]))
    return pd.concat(out, ignore_index=True)[["date", "series_id", "value", "source", "source_url"]]


def collect_gpr(session: requests.Session | None = None, sleep=time.sleep) -> dict:
    s = session or _session()
    spec = load_covariate_spec()
    m = _fetch(s, GPR_MONTHLY_XLS, sleep=sleep).content
    _keep_file(m, "data_gpr_export.xls", GPR_MONTHLY_XLS, "Caldara-Iacoviello GPR, monthly (as downloaded)")
    sleep(PAUSE)
    d = _fetch(s, GPR_DAILY_XLS, sleep=sleep).content
    _keep_file(d, "data_gpr_daily_recent.xls", GPR_DAILY_XLS, "Caldara-Iacoviello GPR, daily (as downloaded)")
    monthly = _gpr_monthly_rows(m, _series("gpr_monthly", spec))
    daily = _gpr_daily_rows(d, _series("gpr_daily", spec))
    r1 = _save(monthly, "macro_gpr_monthly", GPR_MONTHLY_XLS, note="parsed from macro_files/data_gpr_export.xls")
    r2 = _save(daily, "macro_gpr_daily", GPR_DAILY_XLS, note="parsed from macro_files/data_gpr_daily_recent.xls")
    return {"ok": True, "monthly": r1, "daily": r2,
            "series": monthly.groupby("series_id").size().to_dict() | daily.groupby("series_id").size().to_dict()}


# ----------------------------------------------------------------------------- NY Fed recession probability

def _nyfed_rows(xls: bytes, sp: dict) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(xls), sheet_name="rec_prob")
    if not {"Date", "Rec_prob"} <= set(raw.columns):
        raise RuntimeError(f"NY Fed file layout changed: columns {list(raw.columns)}")
    raw = raw.dropna(subset=["Rec_prob"])
    target = pd.to_datetime(raw["Date"]) + pd.offsets.MonthEnd(0)
    info = target - pd.DateOffset(months=12) + pd.offsets.MonthEnd(0)
    return pd.DataFrame({"date": target.dt.date.astype(str), "info_date": info.dt.date.astype(str),
                         "series_id": sp["id"], "value": raw["Rec_prob"].astype(float),
                         "source": "Federal Reserve Bank of New York", "source_url": sp["page_url"]})


def collect_nyfed(session: requests.Session | None = None, sleep=time.sleep) -> dict:
    s = session or _session()
    sp = _series("nyfed")[0]
    x = _fetch(s, NYFED_XLS, sleep=sleep).content
    _keep_file(x, "nyfed_allmonth.xls", NYFED_XLS, "NY Fed yield-curve recession probability (as downloaded)")
    df = _nyfed_rows(x, sp)
    res = _save(df, "macro_nyfed_recprob", NYFED_XLS,
                note="date = target month (forecast); info_date = month whose spread produced it (date - 12 months)")
    return {**res, "series": {sp["id"]: int(len(df))}, "latest_target": df["date"].max()}


# ----------------------------------------------------------------------------- IMF WEO (DataMapper)

def _imf_rows(payload: dict, sp: dict, retrieved_year: int) -> pd.DataFrame:
    vals = (payload.get("values") or {}).get(sp["id"], {})
    wanted = set(sp["countries"])          # the API may return every country; keep only the configured ones
    rows = [{"date": f"{int(y)}-12-31", "year": int(y), "country": c, "series_id": sp["id"], "value": float(v),
             "is_projection": int(y) >= retrieved_year, "source": "IMF World Economic Outlook (DataMapper)",
             "source_url": sp["page_url"]}
            for c, by_year in vals.items() if c in wanted for y, v in by_year.items() if v is not None]
    return pd.DataFrame(rows)


def collect_imf(session: requests.Session | None = None, sleep=time.sleep) -> dict:
    s = session or _session()
    year = dt.date.today().year
    frames, counts = [], {}
    for sp in _series("imf"):
        r = _fetch(s, f"{IMF_DATAMAPPER}/{sp['id']}/" + "/".join(sp["countries"]), sleep=sleep)
        df = _imf_rows(r.json(), sp, year)
        missing = sorted(set(sp["countries"]) - set(df["country"])) if len(df) else sp["countries"]
        if missing:
            raise RuntimeError(f"IMF {sp['id']}: no data for {missing}")
        frames.append(df)
        counts[sp["id"]] = int(len(df))
        sleep(PAUSE)
    out = pd.concat(frames, ignore_index=True)
    res = _save(out, "macro_imf_weo", IMF_DATAMAPPER,
                note=f"latest WEO vintage as of {_today()}; years >= {year} flagged is_projection (excluded from the panel)")
    return {**res, "series": counts, "projection_rows": int(out["is_projection"].sum())}


MACRO_COLLECTORS: dict[str, Any] = {"fred": collect_fred, "eia": collect_eia, "gpr": collect_gpr,
                                    "nyfed": collect_nyfed, "imf": collect_imf}
