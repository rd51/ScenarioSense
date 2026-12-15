"""Kind-2 evaluation runner: the early-warning model against the pre-registered baseline and the trivial policies
(config/kind2_eval.yaml).

AUXILIARY - not a hypothesis (prereg `kind2_early_warning`). There is no supported / not-supported outcome; the run
reports what the backtest shows:
  * the backtest itself is models.kind2.backtest (annual origins, label-known cutoff, cost-minimising threshold on the
    validation block, moving-block CI of the AUC difference);
  * this module gates it on the protocol (real runs need sign-off; synthetic runs take only flagged rows), holds it
    to the prereg data cut (label windows close by 2026-11-26), adds the per-stream breakdown with the "bar 0"
    artifact surfaced, runs the alternative target beside the primary one, and states a descriptive reading.
Synthetic results are never saved or logged.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..data.schema import UAE_REGULATORS
from . import harness as H
from .metrics import roc_auc
from .splits import DATA_CUT

CONFIG = paths.CONFIG_DIR / "kind2_eval.yaml"
REPORT = paths.ROOT / "reports" / "kind2_result.json"
STATUS = "auxiliary - not a hypothesis"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _per_stream(rows: pd.DataFrame, panel: pd.DataFrame, ratio: float, min_pos: int) -> dict:
    from ..models.kind2 import expected_cost

    bars = panel.set_index(["stream", "t"])["surge_bar"] if "surge_bar" in panel else None
    out = {}
    for s, g in rows.groupby("stream"):
        y = g["y"].to_numpy(int)
        r = {"rows": int(len(g)), "positives": int(y.sum()), "base_rate": round(float(y.mean()), 4)}
        if bars is not None:
            b = bars.reindex(pd.MultiIndex.from_arrays([g["stream"], g["t"]])).to_numpy(float)
            r["share_origins_bar_0"] = round(float(np.mean(b == 0)), 4)
        if y.sum() < min_pos or y.sum() == len(y):
            r["auc"] = f"not reported: {int(y.sum())} positive(s) of {len(y)} (min {min_pos}, both classes needed)"
        else:
            r["auc"] = {m: roc_auc(y, g[f"p_{m}"].to_numpy(float)) for m in ("baseline", "model")}
        r["cost"] = {m: expected_cost(y, g[f"alarm_{m}"].to_numpy(bool), ratio) for m in ("baseline", "model")}
        r["cost"]["never_alarm"] = expected_cost(y, np.zeros(len(y), bool), ratio)
        r["cost"]["always_alarm"] = expected_cost(y, np.ones(len(y), bool), ratio)
        r["recall"] = {m: float(g.loc[g["y"] == 1, f"alarm_{m}"].mean()) if y.sum() else None
                       for m in ("baseline", "model")}
        out[str(s)] = r
    return out


def reading(pooled: dict) -> dict:
    """The descriptive statements config/kind2_eval.yaml `report.reading` allows - nothing stronger."""
    if "auc_model" not in pooled:
        return {"leading_indicators_add_signal": None, "useful_as_alarm": None, "note": pooled.get("note")}
    ci = pooled.get("auc_delta_ci95")
    return {"leading_indicators_add_signal": bool(ci and ci[0] > 0),
            "auc_delta_ci95": ci,
            "useful_as_alarm": bool(pooled["beats_trivial_policies"]),
            "note": "auxiliary early warning; descriptive only, no hypothesis is decided"}


def evaluate(proto: H.Protocol, streams: pd.DataFrame, cov: pd.DataFrame, cfg: dict | None = None,
             data_end=None, last_origin_year: int | None = None) -> dict:
    """One target: build the panel, backtest, pooled + per-stream report. `streams`: stream, date, is_synthetic."""
    from ..models import kind2 as K

    cfg = cfg or K.load_config()
    H.check_data(proto, streams)
    if streams["stream"].isin(UAE_REGULATORS).any():
        raise H.ProtocolError("UAE events never train a model (L3); Kind-2 is fitted on US history")
    dates = pd.to_datetime(streams["date"])
    cut = DATA_CUT + pd.Timedelta(days=1)
    end = pd.Timestamp(data_end) if data_end is not None else dates.max() + pd.Timedelta(days=1)
    dropped = 0
    if proto.mode == "real":
        dropped = int((dates >= cut).sum())
        streams, end = streams[dates < cut], min(end, cut)
    panel = K.build_panel(streams[["stream", "date"]].assign(date=pd.to_datetime(streams["date"])), cov, cfg,
                          data_end=end)
    bt = K.backtest(panel, cfg, last_origin_year, keep_rows=True)
    rows = bt.pop("rows")
    mc = load_config()["report"]
    per_stream = _per_stream(rows, panel, float(cfg["cost_missed_to_false_alarm"]), int(mc["min_positives_per_stream"]))
    return {"target": cfg["target"]["kind"], "status": STATUS, "data_end": str(end.date()),
            "events_after_data_cut_dropped": dropped, "pooled": bt["pooled"], "reading": reading(bt["pooled"]),
            "per_stream": per_stream, "per_origin": bt["per_origin"], "features": bt["features"],
            "rows_scored": bt["rows_scored"], "kind2_config_sha256": bt["config_sha256"]}


def run(proto: H.Protocol, inputs: dict[str, tuple[pd.DataFrame, pd.DataFrame]], cfg: dict | None = None,
        last_origin_year: int | None = None) -> dict:
    """inputs: {target kind: (streams, daily indicators)}; the primary target (config) is required, the alternative
    is reported beside it when given."""
    import copy

    from ..models import kind2 as K

    tc = load_config()["targets"]
    if tc["primary"] not in inputs:
        raise ValueError(f"the primary target {tc['primary']!r} is required")
    base = cfg or K.load_config()
    out = {"status": STATUS, "mode": proto.mode, "prereg_sha256": proto.sha256,
           "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    for role in ("primary", "alternative"):
        kind = tc[role]
        if kind not in inputs:
            out[role] = {"target": kind, "note": "not run (no inputs given)"}
            continue
        c = copy.deepcopy(base)
        c["target"]["kind"] = kind
        streams, cov = inputs[kind]
        out[role] = evaluate(proto, streams, cov, c, last_origin_year=last_origin_year)
    return out


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic Kind-2 results are never saved as results")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return REPORT


def log(result: dict) -> str:
    """MLflow, tagged as an evaluation run (auxiliary). Refuses synthetic results, as log_result does."""
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic results are never logged as evaluation runs")
    from ..repro import mlflow_setup
    from . import prereg

    mlflow = mlflow_setup("scenariosense-evaluation")
    with mlflow.start_run(run_name=f"Kind-2-{result['run_at']}") as r:
        mlflow.set_tags({prereg.EVAL_STAGE_TAG[0]: prereg.EVAL_STAGE_TAG[1], "prereg_sha256": result["prereg_sha256"],
                         "hypothesis": "Kind-2 (auxiliary)", "outcome": "descriptive"})
        mlflow.log_text(json.dumps(result, indent=2, default=str), "kind2.json")
        return r.info.run_id


# ============================================================================= real inputs


def real_inputs() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    import copy

    from ..models import kind2 as K

    ev = pd.read_parquet(paths.EVENTS_PARQUET)
    cov = pd.read_parquet(paths.PROCESSED_DIR / "covariates_daily.parquet")
    out = {}
    for kind in load_config()["targets"].values():
        c = copy.deepcopy(K.load_config())
        c["target"]["kind"] = kind
        s, _ = K.event_streams(ev, c)
        out[kind] = (s.assign(is_synthetic=False), cov)
    return out


def readiness() -> dict:
    from . import prereg

    todo = []
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    for p in (paths.EVENTS_PARQUET, paths.PROCESSED_DIR / "covariates_daily.parquet"):
        if not p.exists():
            todo.append(f"missing {p.name}")
    todo += load_config()["before_any_real_run"]
    return {"ready": not todo, "waiting_for": todo, "status": STATUS}


def simulate(seed: int = 1, effect: float = 1.2, years: int = 30):
    """models.kind2.simulate as flagged synthetic streams (never evidence)."""
    from ..models import kind2 as K

    ev, cov = K.simulate(years=years, effect=effect, seed=seed)
    return ev.assign(is_synthetic=True), cov
