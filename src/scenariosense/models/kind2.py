"""Kind-2 early warning (CLAUDE.md §6; prereg `kind2_early_warning`; config/kind2.yaml). AUXILIARY - not a hypothesis.

    P(an enforcement episode starts in [t, t + h) | what is known at the start of day t),   h = 90 days

- Unit: (regulator, weekly origin t). Default target `surge`: the regulator's count in [t, t+h) exceeds the 90th
  percentile of its own h-day counts over the 5 years before t (trailing, so the bar uses no future data); with
  `onset_only`, origins already inside a surge are dropped, so a positive is a START. Alternative `severe_penalty`:
  one US-wide stream, positive iff a penalty >= $100M (Dec-2025 USD) is announced in [t, t+h).
- Baseline (prereg): logistic regression on lagged event counts. Model: the same logistic regression plus real-time
  leading indicators from the as-of daily panel. Series flagged real_time: false (USREC, IMF) are refused.
- Backtest: annual origins T; train on origins whose label window has closed by T (t + h <= T); the threshold
  minimises 10*FN + FP on the last 2 years of those; the test year is [T, T+1y). ROC-AUC per origin and pooled,
  cost and recall at the threshold, against the trivial always-alarm / never-alarm policies.

Features at t use events strictly before day t and indicator rows up to day t-1. Labels use days t .. t+h-1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import paths
from ..data.schema import UAE_REGULATORS
from ..eval.metrics import roc_auc

CONFIG = paths.CONFIG_DIR / "kind2.yaml"
DAY = pd.Timedelta(days=1)
LOG_CHANGE = {"RWTC", "RBRTE"}
NOT_REALTIME_FALLBACK = {"USREC"}


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def config_sha256() -> str:
    from ..repro import sha256_text_file

    return sha256_text_file(CONFIG)


def not_realtime_columns() -> set[str]:
    meta = paths.PROCESSED_DIR / "covariates_meta.json"
    out = set(NOT_REALTIME_FALLBACK)
    if meta.exists():
        out |= set(json.loads(meta.read_text(encoding="utf-8")).get("not_realtime_columns", []))
    return out


def indicator_columns(cfg: dict) -> list[str]:
    li = cfg["features"]["leading_indicators"]
    return list(dict.fromkeys(li["level"] + li["mean_30d"] + li["change_90d"]))


# ============================================================================= streams


def event_streams(events: pd.DataFrame | None = None, cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per event: columns stream, date. `surge`: one stream per US regulator; `severe_penalty`: one stream
    'US' of penalties at or above the threshold (CPI-adjusted, from the shared H2 severity frame)."""
    cfg = cfg or load_config()
    d = cfg["data"]
    if set(d["regulators"]) & UAE_REGULATORS:
        raise ValueError("UAE events never train a model (L3); Kind-2 is fitted on US history")
    ev = pd.read_parquet(paths.EVENTS_PARQUET) if events is None else events
    kind = cfg["target"]["kind"]
    if kind == "severe_penalty":
        from .dl2 import severity_frame

        sf, _ = severity_frame(ev)
        sf = sf[sf["y"] >= cfg["target"]["severe_penalty"]["threshold_usd"]]
        out = pd.DataFrame({"stream": "US", "date": pd.to_datetime(sf["action_date"]).dt.normalize()})
        return out.reset_index(drop=True), {"kind": kind, "events": int(len(out))}
    if kind != "surge":
        raise ValueError(f"unknown target kind {kind!r}")
    keep = ev["regulator"].isin(d["regulators"])
    if "is_synthetic" in ev:
        keep &= ~ev["is_synthetic"].fillna(False).astype(bool)
    if d["enforcement_only"] and "is_enforcement" in ev:
        keep &= ev["is_enforcement"].fillna(False).astype(bool)
    if "date_precision" in ev:
        keep &= ev["date_precision"].eq("day")
    dates = pd.to_datetime(ev["action_date"], errors="coerce")
    keep &= dates.notna()
    out = pd.DataFrame({"stream": ev.loc[keep, "regulator"].to_numpy(), "date": dates[keep].dt.normalize().to_numpy()})
    return out, {"kind": kind, "events": int(len(out)), "by_stream": out["stream"].value_counts().to_dict()}


# ============================================================================= panel


def build_panel(streams: pd.DataFrame, cov_daily: pd.DataFrame | None = None, cfg: dict | None = None,
                data_end=None, origins: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """One row per (stream, origin t): baseline features, leading indicators, label y (NaN when the label window
    runs past `data_end`)."""
    cfg = cfg or load_config()
    h = int(cfg["horizon_days"])
    tgt = cfg["target"]
    surge = tgt["kind"] == "surge"
    bad = set(indicator_columns(cfg)) & not_realtime_columns()
    if bad:
        raise ValueError(f"{sorted(bad)} are not real-time series (real_time: false) and can never be Kind-2 "
                         "leading indicators (look-ahead)")
    cov = pd.read_parquet(paths.PROCESSED_DIR / "covariates_daily.parquet") if cov_daily is None else cov_daily
    cov = cov.sort_index()
    data_end = pd.Timestamp(data_end) if data_end is not None else streams["date"].max() + DAY
    day0 = min(streams["date"].min(), pd.Timestamp(cfg["data"]["start"])) - pd.Timedelta(days=400)
    grid = pd.date_range(day0, data_end + pd.Timedelta(days=h + 1), freq="D")
    if origins is None:
        origins = pd.date_range(cfg["data"]["start"], data_end, freq=f"{cfg['data']['origin_every_days']}D")
    oi = grid.get_indexer(origins)
    trailing = int(round(tgt["surge"]["trailing_years"] * 365.25))
    rows = []
    for s, g in streams.groupby("stream"):
        daily = np.bincount(grid.get_indexer(g["date"]), minlength=len(grid)).astype(float)
        C = np.concatenate([[0.0], np.cumsum(daily)])         # C[i] = events on days < grid[i]
        first = g["date"].min()
        f = pd.DataFrame({"stream": s, "t": origins})
        for w in cfg["features"]["counts_windows_days"]:
            f[f"log_count_{w}d"] = np.log1p(C[oi] - C[np.maximum(oi - w, 0)])
        has = np.flatnonzero(daily)
        pos = np.searchsorted(has, oi, side="left") - 1         # last event day strictly before t
        last = np.where(pos >= 0, has[np.maximum(pos, 0)], -1)
        f["log_days_since_last"] = np.log1p(np.where(last >= 0, oi - last, 3650))
        fut = C[np.minimum(oi + h, len(grid))] - C[oi]
        known = (origins + pd.Timedelta(days=h)) <= data_end
        if surge:
            H = pd.Series(C[h:len(grid) + 1] - C[:len(grid) + 1 - h], index=np.arange(h, len(grid) + 1))
            thr = H.rolling(trailing, min_periods=trailing).quantile(tgt["surge"]["quantile"])
            thr_t = thr.reindex(oi).to_numpy()
            cur = H.reindex(oi).to_numpy()
            f["in_surge_now"] = (cur > thr_t).astype(float)
            f["surge_bar"] = thr_t
            y = (fut > thr_t).astype(float)
            ok = ~np.isnan(thr_t) & (origins >= first + pd.Timedelta(days=trailing))
            if tgt["surge"]["onset_only"]:
                ok &= f["in_surge_now"].to_numpy() == 0
        else:
            y = (fut > 0).astype(float)
            ok = origins >= first
        f["y"] = np.where(known, y, np.nan)
        rows.append(f[np.asarray(ok)])
    panel = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return _add_indicators(panel, cov, cfg).sort_values(["t", "stream"]).reset_index(drop=True)


def _add_indicators(panel: pd.DataFrame, cov: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    li = cfg["features"]["leading_indicators"]
    asof = cov.reindex(pd.date_range(cov.index.min(), cov.index.max(), freq="D")).ffill()
    t1 = panel["t"] - DAY                                        # the last row knowable at the start of day t
    for c in li["level"]:
        panel[c] = asof[c].reindex(t1).to_numpy()
    for c in li["mean_30d"]:
        panel[f"{c}_mean30"] = asof[c].rolling(30, min_periods=20).mean().reindex(t1).to_numpy()
    for c in li["change_90d"]:
        now, then = asof[c].reindex(t1).to_numpy(), asof[c].reindex(t1 - pd.Timedelta(days=90)).to_numpy()
        # prices: asinh difference ~ log change, but defined for WTI's negative print of 20 April 2020
        panel[f"{c}_chg90"] = np.arcsinh(now) - np.arcsinh(then) if c in LOG_CHANGE else now - then
    return panel


def feature_sets(panel: pd.DataFrame, cfg: dict) -> dict[str, list[str]]:
    base = [c for c in panel.columns if c.startswith("log_count_") or c in ("log_days_since_last", "in_surge_now")]
    base = [c for c in base if panel[c].nunique() > 1]
    li = cfg["features"]["leading_indicators"]
    ind = li["level"] + [f"{c}_mean30" for c in li["mean_30d"]] + [f"{c}_chg90" for c in li["change_90d"]]
    return {"baseline": base, "model": base + ind}


def _design(panel: pd.DataFrame, cols: list[str], streams: list[str]) -> np.ndarray:
    X = panel[cols].to_numpy(float)
    if len(streams) > 1:
        X = np.hstack([X, (panel["stream"].to_numpy()[:, None] == np.array(streams)[None, :]).astype(float)])
    return X


# ============================================================================= model, threshold, cost


def expected_cost(y: np.ndarray, alarm: np.ndarray, ratio: float) -> float:
    y, alarm = np.asarray(y, int), np.asarray(alarm, bool)
    return float((ratio * np.sum((y == 1) & ~alarm) + np.sum((y == 0) & alarm)) / max(len(y), 1))


def cost_threshold(y: np.ndarray, p: np.ndarray, ratio: float) -> float:
    """The alarm threshold (alarm iff p >= thr) minimising ratio*FN + FP; ties -> the higher threshold."""
    cands = np.unique(np.concatenate([p, [np.inf]]))
    costs = [expected_cost(y, p >= c, ratio) for c in cands]
    best = min(costs)
    return float(max(c for c, v in zip(cands, costs) if v == best))


@dataclass
class Kind2Classifier:
    cfg: dict
    cols: list
    streams: list = field(default_factory=list)
    pipe: object = None

    def fit(self, panel: pd.DataFrame) -> "Kind2Classifier":
        self.streams = sorted(panel["stream"].unique().tolist())
        m = self.cfg["model"]
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=m["C"], class_weight=m["class_weight"],
                                                                       max_iter=5000))
        self.pipe.fit(_design(panel, self.cols, self.streams), panel["y"].to_numpy(int))
        return self

    def predict_proba(self, panel: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(_design(panel, self.cols, self.streams))[:, 1]


# ============================================================================= backtest


def _complete(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return panel.dropna(subset=cols + ["y"])


def backtest(panel: pd.DataFrame, cfg: dict | None = None, last_origin_year: int | None = None,
             keep_rows: bool = False) -> dict:
    """`keep_rows`: also return the scored test rows (stream, t, y, p_*, alarm_*) for per-stream reporting."""
    cfg = cfg or load_config()
    h, ratio = int(cfg["horizon_days"]), float(cfg["cost_missed_to_false_alarm"])
    bt = cfg["backtest"]
    sets = feature_sets(panel, cfg)
    panel = _complete(panel, sets["model"])                     # both models score the SAME rows
    last = last_origin_year or int(panel["t"].max().year)
    per, pooled = [], {k: [] for k in ("t", "stream", "y", "baseline", "model", "alarm_baseline", "alarm_model")}
    for year in range(bt["first_origin_year"], last + 1):
        T = pd.Timestamp(f"{year}-01-01")
        cut = T - pd.Timedelta(days=h)
        train = panel[panel["t"] <= cut]
        val_from = cut - pd.DateOffset(years=bt["validation_years"])
        early, val = train[train["t"] <= val_from], train[train["t"] > val_from]
        test = panel[(panel["t"] >= T) & (panel["t"] < T + pd.DateOffset(years=1))]
        row = {"origin": str(T.date()), "train": len(train), "validation": len(val), "test": len(test)}
        if (min(len(early), len(val), len(test)) == 0 or early["y"].nunique() < 2 or train["y"].nunique() < 2):
            per.append({**row, "skipped": "a block is empty or single-class"})
            continue
        y = test["y"].to_numpy(int)
        row.update(positives=int(y.sum()), base_rate=round(float(y.mean()), 4),
                   cost_always_alarm=expected_cost(y, np.ones(len(y), bool), ratio),
                   cost_never_alarm=expected_cost(y, np.zeros(len(y), bool), ratio))
        for name, cols in sets.items():
            thr = cost_threshold(val["y"].to_numpy(int),
                                 Kind2Classifier(cfg, cols).fit(early).predict_proba(val), ratio)
            p = Kind2Classifier(cfg, cols).fit(train).predict_proba(test)
            alarm = p >= thr
            row[name] = {"auc": roc_auc(y, p), "threshold": thr, "cost": expected_cost(y, alarm, ratio),
                         "recall": float(alarm[y == 1].mean()) if y.sum() else None,
                         "alarm_rate": float(alarm.mean())}
            pooled[name].extend(p.tolist())
            pooled[f"alarm_{name}"].extend(alarm.tolist())
        pooled["t"].extend(test["t"].tolist())
        pooled["stream"].extend(test["stream"].tolist())
        pooled["y"].extend(y.tolist())
        per.append(row)
    out = {"per_origin": per, "pooled": _pooled(pooled, cfg), "features": sets,
           "rows_scored": int(len(panel)), "config_sha256": config_sha256(), "status": "auxiliary - not a hypothesis"}
    if keep_rows:
        out["rows"] = pd.DataFrame({"stream": pooled["stream"], "t": pooled["t"], "y": pooled["y"],
                                    "p_baseline": pooled["baseline"], "p_model": pooled["model"],
                                    "alarm_baseline": pooled["alarm_baseline"], "alarm_model": pooled["alarm_model"]})
    return out


def _pooled(d: dict, cfg: dict) -> dict:
    if not d["y"]:
        return {"note": "no origin could be scored"}
    y = np.array(d["y"], int)
    pb, pm = np.array(d["baseline"]), np.array(d["model"])
    ratio = float(cfg["cost_missed_to_false_alarm"])
    bb = cfg["backtest"]["block_bootstrap"]
    weeks = pd.Series(pd.to_datetime(d["t"])).dt.to_period("W").to_numpy()
    uw = pd.unique(weeks)
    block_of = {w: i // bb["block_weeks"] for i, w in enumerate(uw)}
    blk = np.array([block_of[w] for w in weeks])
    groups = [np.flatnonzero(blk == b) for b in range(blk.max() + 1)]
    rng = np.random.default_rng(bb["seed"])
    deltas = []
    for _ in range(bb["draws"]):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        deltas.append(roc_auc(y[idx], pm[idx]) - roc_auc(y[idx], pb[idx]))
    deltas = np.array(deltas)
    deltas = deltas[~np.isnan(deltas)]
    out = {"rows": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
           "auc_baseline": roc_auc(y, pb), "auc_model": roc_auc(y, pm),
           "auc_delta_ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]
           if len(deltas) else None,
           "auc_delta_ci_method": f"moving blocks of {bb['block_weeks']} weeks, {bb['draws']} draws, seed {bb['seed']}",
           "cost": {"model": expected_cost(y, np.array(d["alarm_model"]), ratio),
                    "baseline": expected_cost(y, np.array(d["alarm_baseline"]), ratio),
                    "always_alarm": expected_cost(y, np.ones(len(y), bool), ratio),
                    "never_alarm": expected_cost(y, np.zeros(len(y), bool), ratio)},
           "recall": {"model": float(np.array(d["alarm_model"])[y == 1].mean()) if y.sum() else None,
                      "baseline": float(np.array(d["alarm_baseline"])[y == 1].mean()) if y.sum() else None}}
    best_trivial = min(out["cost"]["always_alarm"], out["cost"]["never_alarm"])
    out["beats_trivial_policies"] = out["cost"]["model"] < best_trivial
    return out


# ============================================================================= live score (auxiliary, for the agents)


def score_now(panel: pd.DataFrame, as_of, cfg: dict | None = None) -> list[dict]:
    """Fit on every row whose label is known by `as_of`, then score the origin `as_of`. Output per stream, in the
    shape proposed for S4 (contracts/S4_interface.md): an auxiliary probability with its threshold, never a number
    for the scenario card's band."""
    cfg = cfg or load_config()
    h, ratio = int(cfg["horizon_days"]), float(cfg["cost_missed_to_false_alarm"])
    as_of = pd.Timestamp(as_of)
    cols = feature_sets(panel, cfg)["model"]
    known = _complete(panel[panel["t"] + pd.Timedelta(days=h) <= as_of], cols)
    val_from = known["t"].max() - pd.DateOffset(years=cfg["backtest"]["validation_years"])
    thr = cost_threshold(known.loc[known["t"] > val_from, "y"].to_numpy(int),
                         Kind2Classifier(cfg, cols).fit(known[known["t"] <= val_from])
                         .predict_proba(known[known["t"] > val_from]), ratio)
    clf = Kind2Classifier(cfg, cols).fit(known)
    now = panel[panel["t"] == as_of].dropna(subset=cols)
    p = clf.predict_proba(now) if len(now) else []
    return [{"model_ref": f"Kind-2:{config_sha256()[:12]}", "stream": s, "as_of": str(as_of.date()),
             "horizon_days": h, "target": cfg["target"]["kind"], "p": float(pi), "threshold": thr,
             "alarm": bool(pi >= thr), "note": "auxiliary early warning; accuracy is the backtest's, not this call's"}
            for s, pi in zip(now["stream"], p)]


# ============================================================================= simulation (tests, smoke runs)


def simulate(years: int = 30, lead_days: int = 45, effect: float = 1.2, seed: int = 0,
             cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two event streams whose daily rate rises with a slowly moving indicator VIXCLS, `lead_days` ahead of the
    events; every other indicator is noise. Synthetic - never written to data/, never evidence."""
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    days = pd.date_range(pd.Timestamp(cfg["data"]["start"]) - pd.DateOffset(years=7), periods=int(years * 365.25),
                         freq="D")
    n = len(days)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.995 * x[i - 1] + rng.normal(0, 0.1)
    x = x / x.std()
    cov = pd.DataFrame({c: rng.normal(size=n).cumsum() * 0.05 + 3 for c in indicator_columns(cfg)}, index=days)
    cov["VIXCLS"] = 20 + 5 * x
    driver = np.concatenate([np.zeros(lead_days), x[:-lead_days]])
    rows = []
    for s, base in (("A", 0.3), ("B", 0.15)):
        k = rng.poisson(base * np.exp(effect * driver))
        rows.append(pd.DataFrame({"stream": s, "date": np.repeat(days, k)}))
    return pd.concat(rows, ignore_index=True), cov
