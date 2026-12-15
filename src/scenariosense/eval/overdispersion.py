"""H3 prerequisite: overdispersion of monthly enforcement counts (prereg H3 `prerequisite`).

    "overdispersion test first (dispersion index of monthly counts, Cameron-Trivedi test); reported whatever the
     result"

Per US regulator, on the SAME event sequence and macro panel as the H3 models (models/dl3.py `event_sequence`,
`z_panel`):
  - dispersion index Var/Mean of monthly counts (1 under Poisson);
  - Cameron & Trivedi (1990) regression test, H0 alpha = 0 in Var = mu + alpha mu^2, against TWO means:
      homogeneous  mu = the sample mean (the prereg's literal test), and
      covariate    mu = the fitted H3 NHPP comparator (log-linear in monthly z), the more telling one: excess
                   variance a macro-driven Poisson rate already explains is not evidence of self-excitation;
  - Holm-adjusted p-values across regulators (reported; the prereg sets no decision on this prerequisite).

Counted units: PRIMARY = batch events (the prereg H3 tie rule: same-day events of one regulator = one batch), so
same-day publication batching does not pass for clustering; SENSITIVITY = raw events.

Runs only through the harness protocol: `open_protocol("synthetic")` accepts only synthetic rows; a run on real
events needs `open_protocol("real")`, i.e. the lock AND status `approved`. Overdispersion is a prerequisite, not
evidence for H3: overdispersed counts are consistent with self-excitation, with an omitted covariate, or with
publication habits alike - the result is reported, never used to pick a model.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import paths
from ..baselines.counts import LogLinearPoisson
from ..models import dl3
from . import metrics as M
from .harness import Protocol, ProtocolError, check_data
from .stats import holm

RESULT = paths.ROOT / "artifacts" / "eval" / "h3_overdispersion.json"


def monthly_counts(seq: pd.DataFrame, regulator: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Months in [start, end) (both month starts): batch count and raw-event count (sum of marks)."""
    g = seq[(seq["regulator"] == regulator) & (seq["date"] >= start) & (seq["date"] < end)]
    months = pd.period_range(start, end - pd.Timedelta(days=1), freq="M")
    m = pd.to_datetime(g["date"]).dt.to_period("M")
    return pd.DataFrame({"batches": m.value_counts().reindex(months, fill_value=0),
                         "events": g.groupby(m)["mark"].sum().reindex(months, fill_value=0)}, index=months)


def _nhpp_mu(seq: pd.DataFrame, regulator: str, start: pd.Timestamp, end: pd.Timestamp, z: pd.DataFrame,
             unit: str) -> np.ndarray:
    """Fitted monthly means of the H3 NHPP comparator (log-linear in monthly z) for this regulator."""
    g = seq[(seq["regulator"] == regulator) & (seq["date"] >= start) & (seq["date"] < end)]
    times = pd.Series(np.repeat(g["date"].to_numpy(), g["mark"].astype(int).to_numpy()) if unit == "events"
                      else g["date"].to_numpy())
    nh = LogLinearPoisson().fit(times, start, end, z)
    mo = LogLinearPoisson._monthly(times, start, end)
    return np.exp(nh.b0 + nh._z(z[nh._cols], mo.index) @ nh.b) * mo["days"].to_numpy(float)


def run(proto: Protocol, events: pd.DataFrame, z: pd.DataFrame | None = None, end=None,
        min_months: int = 24) -> dict:
    """Dispersion index and Cameron-Trivedi tests per regulator. `end` = first month NOT included (default: the month
    of the last event, so a partial month is never counted)."""
    check_data(proto, events)
    synthetic = proto.mode == "synthetic"
    seq, info = dl3.event_sequence(events, synthetic_only=synthetic)
    z = dl3.z_panel() if z is None else z
    z = z[dl3.load_config()["covariates"]["series"]]
    end = (pd.Timestamp(end) if end is not None else seq["date"].max()).to_period("M").start_time
    out: dict = {"prereg": proto.h("H3")["prerequisite"], "mode": proto.mode, "prereg_sha256": proto.sha256,
                 "sequence": {k: info[k] for k in ("points", "by_regulator", "ties")},
                 "end_exclusive": str(end.date()), "units": {"primary": "batches", "sensitivity": "events"},
                 "per_regulator": {}, "skipped": {}}
    pvals = {"batches": {}, "events": {}}
    for reg in sorted(seq["regulator"].unique()):
        first = seq.loc[seq["regulator"] == reg, "date"].min()
        start = (first.to_period("M") + 1).start_time               # first FULL month after the first event
        if (end.to_period("M") - start.to_period("M")).n < min_months:
            out["skipped"][reg] = f"fewer than {min_months} full months"
            continue
        mc = monthly_counts(seq, reg, start, end)
        row = {"months": [str(start.date()), str(end.date())], "n_months": int(len(mc))}
        for unit in ("batches", "events"):
            y = mc[unit].to_numpy(float)
            homog = M.cameron_trivedi(y)
            try:
                mu = _nhpp_mu(seq, reg, start, end, z, unit)
                cov = M.cameron_trivedi(y, mu)
            except ValueError as e:                                 # e.g. covariates missing for a month
                cov = {"error": str(e)}
            row[unit] = {"mean": float(y.mean()), "var": float(y.var(ddof=1)),
                         "dispersion_index": M.dispersion_index(y), "cameron_trivedi_homogeneous": homog,
                         "cameron_trivedi_vs_nhpp": cov}
            pvals[unit][f"{reg}|homogeneous"] = homog["p_one_sided"]
            if "p_one_sided" in cov:
                pvals[unit][f"{reg}|vs_nhpp"] = cov["p_one_sided"]
        out["per_regulator"][reg] = row
    out["holm"] = {u: holm(p, proto.alpha) for u, p in pvals.items() if p}
    out["reading"] = ("overdispersion (Var > mean) is NECESSARY for self-excitation to matter but not sufficient: "
                      "omitted covariates or publication habits give it too. Against the NHPP mean it measures "
                      "excess variance the macro-driven rate does not explain.")
    return out


def save(result: dict) -> str:
    """Write a REAL result (with the prereg hash) for decide_h3(overdispersion=...). Synthetic results are refused."""
    if result.get("mode") != "real":
        raise ProtocolError("synthetic overdispersion results are never written as the H3 prerequisite")
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return str(RESULT)


def summary_for_h3(result: dict) -> dict:
    """The compact form decide_h3 records under `overdispersion_prerequisite`."""
    def pick(reg, unit, key):
        v = result["per_regulator"][reg][unit][key]
        return None if "error" in v else {"alpha": round(v["alpha"], 4), "p": v["p_one_sided"]}

    return {"mode": result["mode"], "prereg_sha256": result["prereg_sha256"],
            "primary_unit": "batches",
            "per_regulator": {r: {"dispersion_index": round(v["batches"]["dispersion_index"], 3),
                                  "homogeneous": pick(r, "batches", "cameron_trivedi_homogeneous"),
                                  "vs_nhpp": pick(r, "batches", "cameron_trivedi_vs_nhpp")}
                              for r, v in result["per_regulator"].items()},
            "skipped": result["skipped"]}


def simulate_events(n_months: int = 240, overdispersed: bool = True, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic events table (is_synthetic = True) for two US regulators: Poisson monthly counts with a constant rate,
    or gamma-mixed (negative binomial) counts. Never written to data/, never evidence."""
    cfg = dl3.load_config()
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(cfg["data"]["start"])
    months = pd.period_range(start, periods=n_months, freq="M")
    rows = []
    for reg, rate in (("OCC", 12.0), ("SEC", 20.0)):
        lam = rng.gamma(2.0, rate / 2.0, n_months) if overdispersed else np.full(n_months, rate)
        for mth, k in zip(months, rng.poisson(lam)):
            days = rng.integers(0, mth.days_in_month, k)
            rows += [{"regulator": reg, "action_date": mth.start_time + pd.Timedelta(days=int(d))} for d in days]
    ev = pd.DataFrame(rows)
    ev = ev.assign(event_id=[f"SYN-{i}" for i in range(len(ev))], is_synthetic=True, is_enforcement=True,
                   date_precision="day")
    z = pd.DataFrame(rng.normal(size=(n_months + 2, len(cfg["covariates"]["series"]))),
                     index=pd.period_range(start, periods=n_months + 2, freq="M"), columns=cfg["covariates"]["series"])
    return ev, z
