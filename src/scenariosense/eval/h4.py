"""H4 evaluation runner: the reweighted US mix against UAE-only and the un-weighted US mix (config/h4_eval.yaml).

The decision is `harness.decide_h4`: JSD (base 2) between each predicted Basel L1 mix and the realised mix of UAE
gold events after the origin; supported iff the reweighted mix's JSD minus each comparator's has its whole 95%
bootstrap CI below 0. The mixes are baselines.mix's (prereg weights, Laplace 1, cap 10). This module assembles them
at an origin with no look-ahead:
  * US events (labels from the team-chosen source) and UAE exposure (sectors of UAE events) dated before the origin;
  * UAE-only = the mix of UAE gold events before the origin;
  * the realised mix = UAE gold events from the origin to the prereg data cut.
One PROPOSED origin decides; annual origins are descriptive. Weights, capped sectors, the effective sample size, the
support gap (UAE sectors with no US events) and the stability assumption (within-sector JSD) are reported beside it.
Synthetic results are never saved or logged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..baselines import mix as X
from ..data.basel import BASEL_L1
from ..data.schema import UAE_REGULATORS
from . import harness as H
from .splits import DATA_CUT

CONFIG = paths.CONFIG_DIR / "h4_eval.yaml"
REPORT = paths.ROOT / "reports" / "h4_result.json"
MODEL = "reweighted"
COMPARATORS = ("UAE-only", "US un-weighted")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["action_date"], errors="coerce")


def _check(proto: H.Protocol, us: pd.DataFrame, uae: pd.DataFrame) -> None:
    for df in (us, uae):
        H.check_data(proto, df)
    if us["regulator"].isin(UAE_REGULATORS).any():
        raise H.ProtocolError("UAE events in the US table: UAE events are test-only (L3)")
    if not uae["regulator"].isin(UAE_REGULATORS).all():
        raise H.ProtocolError("non-UAE events in the UAE table")
    bad = set(us["label"].dropna()) - set(BASEL_L1)
    if bad:
        raise ValueError(f"US labels outside Basel L1: {sorted(bad)}")


def at_origin(proto: H.Protocol, us: pd.DataFrame, uae: pd.DataFrame, origin, end=None, *,
              decisive: bool = True) -> dict:
    """us: action_date, entity_sector, label, regulator, is_synthetic. uae: the same with gold_basel_L1 (NaN where
    not gold) in place of label. Test = UAE gold events in [origin, end] (end defaults to the data cut)."""
    _check(proto, us, uae)
    origin = pd.Timestamp(origin)
    end = min(pd.Timestamp(end), DATA_CUT) if end is not None else DATA_CUT
    classes = list(BASEL_L1)
    du, da = _dates(us), _dates(uae)
    us_tr = us[(du < origin) & us["label"].notna()]
    uae_before = uae[da < origin]
    gold_before = uae_before[uae_before["gold_basel_L1"].notna()]
    test = uae[(da >= origin) & (da <= end) & uae["gold_basel_L1"].notna()]
    info = {"origin": str(origin.date()), "test_end": str(end.date()), "n_test": int(len(test)),
            "n_us_train": int(len(us_tr)), "n_uae_exposure": int(len(uae_before)),
            "n_uae_gold_before": int(len(gold_before)), "decisive": decisive}
    if test.empty or us_tr.empty or uae_before.empty:
        why = "no UAE gold event in the test window" if test.empty else (
            "no labelled US event before the origin" if us_tr.empty else "no UAE event before the origin (exposure)")
        return {"outcome": "not_testable", "reason": why, **info}
    rw = X.reweighted_mix(us_tr["label"].tolist(), us_tr["entity_sector"].fillna("unknown").tolist(),
                          uae_before["entity_sector"].fillna("unknown").tolist(), classes)
    mixes = {MODEL: rw.mix,
             "UAE-only": X.uae_only_mix(gold_before["gold_basel_L1"].tolist(), classes),
             "US un-weighted": X.us_unweighted(us_tr["label"].tolist(), classes)}
    res = H.decide_h4(proto, test["gold_basel_L1"].tolist(), mixes, classes, model=MODEL).as_dict()
    if not decisive:
        res["outcome"] = f"descriptive ({res['outcome']})"
    us_sec = set(us_tr["entity_sector"].fillna("unknown"))
    uae_sec = uae_before["entity_sector"].fillna("unknown")
    stab_before = X.stability_jsd(us_tr["label"], us_tr["entity_sector"].fillna("unknown"),
                                  gold_before["gold_basel_L1"], gold_before["entity_sector"].fillna("unknown"), classes)
    res["details"].update(info)
    res["details"].update({
        "classes": classes,
        "mixes": {k: np.round(v, 4).tolist() for k, v in mixes.items()},
        "realised_mix": np.round(np.bincount([classes.index(c) for c in test["gold_basel_L1"]], minlength=len(classes))
                                 / len(test), 4).tolist(),
        "weights_by_sector": {k: round(v, 4) for k, v in rw.weights_by_sector.items()},
        "capped_sectors": rw.capped_sectors, "effective_sample_size": round(rw.effective_sample_size, 1),
        "support_gap": {"uae_sectors_without_us_events": sorted(set(uae_sec) - us_sec),
                        "share_of_uae_exposure": round(float((~uae_sec.isin(us_sec)).mean()), 4)},
        "stability_before_origin": stab_before.round(4).to_dict("records"),
        "severity_scale_parameter": "not applicable to the mix (prereg: DL-2 transfer only)"})
    return res


def run(proto: H.Protocol, us: pd.DataFrame, uae: pd.DataFrame) -> dict:
    cfg = load_config()
    if proto.mode == "real" and not cfg["us_labels"]["source"]:
        raise H.ProtocolError("config/h4_eval.yaml us_labels.source is a TEAM DECISION and is not set")
    out = {"primary": at_origin(proto, us, uae, cfg["origins"]["primary"])}
    out["descriptive"] = {}
    for y in cfg["origins"]["descriptive"]:
        out["descriptive"][str(y)] = at_origin(proto, us, uae, f"{y}-01-01", f"{y}-12-31", decisive=False)
    g = uae[uae["gold_basel_L1"].notna() & (_dates(uae) <= DATA_CUT)]
    ul = us[us["label"].notna()]
    out["stability_all_gold"] = X.stability_jsd(ul["label"], ul["entity_sector"].fillna("unknown"), g["gold_basel_L1"],
                                                g["entity_sector"].fillna("unknown"), list(BASEL_L1)
                                                ).round(4).to_dict("records")
    out.update(mode=proto.mode, prereg_sha256=proto.sha256, us_labels_source=cfg["us_labels"]["source"],
               uae_exposure=cfg["uae_exposure"]["source"])
    return out


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic H4 results are never saved as results")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return REPORT


def log(result: dict) -> str:
    p = result["primary"]
    if "hypothesis" not in p:
        raise ValueError(f"nothing to log: primary outcome {p.get('outcome')}")
    return H.log_result(H.HypothesisResult(**{k: p[k] for k in ("hypothesis", "outcome", "rule", "details", "mode",
                                                                 "prereg_sha256", "prereg_version", "decided_at")}))


# ============================================================================= real inputs


def real_inputs(dl1_pred: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    from ..data import annotation as A

    src = load_config()["us_labels"]["source"]
    ev = pd.read_parquet(paths.EVENTS_PARQUET)
    ev = ev[~ev.get("is_synthetic", pd.Series(False, index=ev.index)).fillna(False).astype(bool)]
    if "date_precision" in ev:
        ev = ev[ev["date_precision"].eq("day")]
    cols = ["event_id", "regulator", "action_date", "entity_sector"]
    us = ev[~ev["regulator"].isin(UAE_REGULATORS)][cols].copy()
    if src == "weak_keyword_v1":
        us["label"] = ev.loc[us.index, "basel_L1_label"]
    elif src == "dl1_predicted":
        if not dl1_pred:
            raise ValueError("us_labels.source is dl1_predicted but no DL-1 predictions were given")
        us["label"] = us["event_id"].map(dl1_pred)
    else:
        raise H.ProtocolError(f"us_labels.source {src!r} is not one of the options (TEAM DECISION)")
    uae = ev[ev["regulator"].isin(UAE_REGULATORS)][cols].copy()
    gold = pd.read_parquet(A.GOLD_PARQUET)[["event_id", "gold_basel_L1"]]
    uae = uae.merge(gold, on="event_id", how="left")
    return us.assign(is_synthetic=False), uae.assign(is_synthetic=False)


def readiness() -> dict:
    from ..data import annotation as A
    from . import prereg

    cfg = load_config()
    todo = []
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    if not cfg["us_labels"]["source"]:
        todo.append("TEAM DECISION: us_labels.source (dl1_predicted | weak_keyword_v1)")
    elif cfg["us_labels"]["source"] == "dl1_predicted":
        todo.append("DL-1 predictions for the US events (a full DL-1 run first)")
    if not A.GOLD_PARQUET.exists():
        todo.append("UAE gold labels: finalise them (annotate check / agreement / finalise)")
    todo.append("TEAM: agree uae_exposure.source and origins.primary (both PROPOSED)")
    return {"ready": not todo, "waiting_for": todo}


# ============================================================================= simulation


def simulate(n_us: int = 6000, n_uae: int = 400, shared: bool = True, uae_share_before: float = 0.08,
             seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic US and UAE tables with different sector mixes. shared=True: P(type | sector) is the same in both
    (the transfer assumption holds); False: the UAE draws types from a different table. `uae_share_before`: the
    share of UAE events dated before 2024 - small is the data-poor case H4 is about. Never evidence."""
    rng = np.random.default_rng(seed)
    classes = list(BASEL_L1)
    sectors = ["banking", "securities_investment", "money_transfer_fx", "insurance"]
    p_type = rng.dirichlet(np.full(len(classes), 0.4), size=len(sectors))
    p_type_uae = p_type if shared else rng.dirichlet(np.full(len(classes), 0.4), size=len(sectors))

    def table(n, p_sec, pt, regs, start, years, before=None):
        s = rng.choice(len(sectors), n, p=p_sec)
        lab = [classes[rng.choice(len(classes), p=pt[k])] for k in s]
        d = pd.Timestamp(start) + pd.to_timedelta(rng.uniform(0, years * 365, n), unit="D")
        if before is not None:                                   # UAE: `before` of the events before 2024, rest after
            early = rng.uniform(size=n) < before
            d = pd.Series(np.where(early, pd.Timestamp("2016-01-01").value, pd.Timestamp("2024-01-01").value))
            span = np.where(early, (pd.Timestamp("2024-01-01") - pd.Timestamp("2016-01-01")).days,
                            (pd.Timestamp("2026-11-26") - pd.Timestamp("2024-01-01")).days)
            d = pd.to_datetime(d) + pd.to_timedelta(rng.uniform(0, 1, n) * span, unit="D")
        return pd.DataFrame({"event_id": [f"SIM-{regs[0]}-{i}" for i in range(n)],
                             "regulator": rng.choice(regs, n), "action_date": d,
                             "entity_sector": [sectors[k] for k in s], "label": lab, "is_synthetic": True})

    us = table(n_us, [0.15, 0.7, 0.1, 0.05], p_type, ["OCC", "SEC"], "2005-01-01", 21)
    uae = table(n_uae, [0.3, 0.2, 0.4, 0.1], p_type_uae, ["CBUAE", "DFSA"], "2016-01-01", 10.8, uae_share_before)
    uae = uae.rename(columns={"label": "gold_basel_L1"})
    uae.loc[rng.uniform(size=len(uae)) < 0.1, "gold_basel_L1"] = None           # not every UAE event is gold
    return us, uae
