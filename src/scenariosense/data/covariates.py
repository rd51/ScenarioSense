"""As-of covariate panel: data/raw/macro_*.csv -> data/processed/covariates_{daily,monthly}.parquet.

    python -m scenariosense build-covariates

A value enters the panel only from the date it could have been known (its `available` date, from the lag rule in
config/covariates.yaml), and is carried forward until the next one becomes available. So joining the panel to an
event on its action date never uses information published after that date. The lag rules are conservative
assumptions, not sourced release calendars, and values are today's vintage (revisions are not undone): series with
real_time: false (USREC, IMF) are flagged in covariates_meta.json and must not be used as Kind-2 leading indicators.
IMF projection years are dropped.
"""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from .. import paths
from ..logging_utils import get_logger
from ..repro import sha256_file
from .collectors.macro import COVARIATES_YAML, load_covariate_spec
from .raw_import import load_manifest

log = get_logger("data.covariates")

RAW_FILES = {"fred": "macro_fred", "eia": "macro_eia", "gpr_monthly": "macro_gpr_monthly",
             "gpr_daily": "macro_gpr_daily", "nyfed": "macro_nyfed_recprob", "imf": "macro_imf_weo"}
DAILY = paths.PROCESSED_DIR / "covariates_daily.parquet"
MONTHLY = paths.PROCESSED_DIR / "covariates_monthly.parquet"
META = paths.PROCESSED_DIR / "covariates_meta.json"
PANEL_START = "1985-01-01"


def available_dates(dates: pd.Series, lag: str, info_dates: pd.Series | None = None) -> pd.Series:
    """First date on which each observation may be used (see the lag glossary in config/covariates.yaml)."""
    d = pd.to_datetime(dates)
    if lag == "daily_1d":
        return d + pd.Timedelta(days=1)
    if lag in ("weekly_7d", "eia_7d"):
        return d + pd.Timedelta(days=7)
    if lag == "month_end_plus_1m":
        return d + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
    if lag == "nyfed_12m":
        if info_dates is None:
            raise ValueError("nyfed_12m needs info_dates")
        return pd.to_datetime(info_dates) + pd.offsets.MonthEnd(0)
    if lag == "imf_annual":
        return pd.to_datetime((d.dt.year + 1).astype(str) + "-05-01")
    raise ValueError(f"unknown lag rule {lag!r}")


def load_long(spec: dict | None = None) -> pd.DataFrame:
    """All raw macro rows as one long table with a panel column name and an `available` date."""
    spec = spec or load_covariate_spec()
    by_id = {s["id"]: s for s in spec["series"]}
    frames = []
    for source, name in RAW_FILES.items():
        f = paths.RAW_DIR / f"{name}.csv"
        if not f.exists():
            log.warning("covariates: %s missing - run `python -m scenariosense collect macro`", f.name)
            continue
        df = pd.read_csv(f)
        df = df[df["series_id"].isin(by_id)]
        if source == "imf":
            df = df[~df["is_projection"].astype(bool)]
            df["column"] = df["series_id"] + "_" + df["country"]
        else:
            df["column"] = df["series_id"]
        lag = df["series_id"].map(lambda s: by_id[s]["lag"])
        parts = []
        for rule, g in df.groupby(lag):
            g = g.copy()
            g["available"] = available_dates(g["date"], rule, g.get("info_date"))
            parts.append(g)
        if parts:
            frames.append(pd.concat(parts))
    if not frames:
        raise FileNotFoundError("no data/raw/macro_*.csv found - run `python -m scenariosense collect macro`")
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out[["column", "series_id", "date", "available", "value"]]


def build_panel(long: pd.DataFrame, start: str = PANEL_START, end: str | None = None) -> pd.DataFrame:
    """Daily as-of panel: for each day t and column, the latest value whose `available` date is <= t."""
    idx = pd.DataFrame({"date": pd.date_range(start, end or dt.date.today().isoformat(), freq="D")})
    panel = idx.set_index("date")
    for col, g in long.groupby("column"):
        g = g.sort_values(["available", "date"]).drop_duplicates("available", keep="last")[["available", "value"]]
        m = pd.merge_asof(idx, g, left_on="date", right_on="available", direction="backward")
        panel[col] = m["value"].to_numpy()
    return panel


def build_covariates() -> dict:
    spec = load_covariate_spec()
    long = load_long(spec)
    daily = build_panel(long)
    monthly = daily.resample("ME").last()
    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(DAILY)
    monthly.to_parquet(MONTHLY)
    by_id = {s["id"]: s for s in spec["series"]}
    man = load_manifest()["files"]
    cols = {}
    for col, g in long.groupby("column"):
        sid = g["series_id"].iloc[0]
        s = by_id[sid]
        cols[col] = {"series_id": sid, "source": s["source"], "frequency": s["frequency"], "lag_rule": s["lag"],
                     "real_time": s["real_time"], "used_for": s["used_for"], "n_obs": int(len(g)),
                     "first_date": str(g["date"].min().date()), "last_date": str(g["date"].max().date()),
                     "first_available": str(g["available"].min().date()),
                     "last_available": str(g["available"].max().date())}
    meta = {"built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "spec_version": spec["version"], "spec_sha256": sha256_file(COVARIATES_YAML),
            "raw_sha256": {n: man.get(n, {}).get("sha256") for n in RAW_FILES.values()},
            "panel": {"start": str(daily.index.min().date()), "end": str(daily.index.max().date()),
                      "daily_rows": int(len(daily)), "monthly_rows": int(len(monthly)), "columns": len(cols)},
            "realtime_columns": sorted(c for c, v in cols.items() if v["real_time"]),
            "not_realtime_columns": sorted(c for c, v in cols.items() if not v["real_time"]),
            "note": "as-of panel; lag rules are conservative assumptions; values are today's vintage; "
                    "IMF projection years dropped",
            "columns": cols}
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("covariates: %d columns, daily %s..%s", len(cols), meta["panel"]["start"], meta["panel"]["end"])
    return {"ok": True, "daily": DAILY.relative_to(paths.ROOT).as_posix(), "monthly": MONTHLY.relative_to(paths.ROOT).as_posix(),
            "meta": META.relative_to(paths.ROOT).as_posix(), **meta["panel"],
            "not_realtime_columns": meta["not_realtime_columns"]}


def load_meta() -> dict:
    return json.loads(META.read_text(encoding="utf-8"))
