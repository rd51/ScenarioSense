"""H3 evaluation runner: DL-3 (Transformer Hawkes) against the homogeneous and non-homogeneous Poisson baselines
(config/h3_eval.yaml).

The decision is `harness.decide_h3`: per-event held-out log-likelihood delta (DL-3 - best Poisson) positive on average
in >= 80% of annual origins, pooled bootstrap 95% CI lower bound > 0, and branching ratio < 1 with CI upper bound < 1;
the overdispersion prerequisite is recorded with it. This module assembles the origins and the models:
  * at each annual origin every model is fitted on the events before it and scored on the same held-out events of
    the following year;
  * the Poisson baselines are one process per regulator (DL-3 is one joint process over the regulators), from each
    regulator's first event, in the same monthly z(t);
  * per-event terms use the pooled split for every model: log lambda_k(t_i) minus the window's total compensator over
    its events, so terms sum to the window log-likelihood and nothing is left unassigned;
  * ties = batch is primary; jitter is a sensitivity run, never decisive.

A real run needs the approved protocol and the real overdispersion result. Synthetic runs exercise the code and are
never saved or logged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..baselines.counts import HomogeneousPoisson, LogLinearPoisson
from . import harness as H

CONFIG = paths.CONFIG_DIR / "h3_eval.yaml"
REPORT = paths.ROOT / "reports" / "h3_result.json"
MODEL = "DL-3"
POISSON = ("homogeneous Poisson", "non-homogeneous Poisson")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _poisson_terms(kind: str, train: pd.DataFrame, held: pd.DataFrame, regulators: list[str], cov_start: list[float],
                   t0: pd.Timestamp, a: float, b: float, z: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Per-event pooled terms on the held-out events (in `held`'s row order) and the window log-likelihood."""
    day = pd.Timedelta(days=1)
    A, B = t0 + a * day, t0 + b * day
    log_lam = np.empty(len(held))
    comp = 0.0
    for r, c in zip(regulators, cov_start):
        start = t0 + c * day
        tr = t0 + train.loc[train["regulator"] == r, "t"].to_numpy(float) * day
        m = HomogeneousPoisson() if kind == POISSON[0] else LogLinearPoisson()
        m = m.fit(pd.Series(tr), start, A) if kind == POISSON[0] else m.fit(pd.Series(tr), start, A, z)
        w = (held["regulator"] == r).to_numpy()
        times = pd.Series(t0 + held.loc[w, "t"].to_numpy(float) * day)
        log_lam[w] = m.log_intensity(times, z)
        comp += m.compensator(max(A, start), B, z)
    n = len(held)
    return log_lam - comp / max(n, 1), float(log_lam.sum() - comp)


def evaluate(proto: H.Protocol, seq: pd.DataFrame, z: pd.DataFrame, years: list[int] | None = None,
             dl3_cfg: dict | None = None, progress: Callable[[str], None] | None = None) -> dict:
    """Every origin at one tie rule -> the pieces decide_h3 needs, with per-origin provenance."""
    from ..models import dl3

    cfg = dl3_cfg or dl3.load_config()
    H.check_data(proto, seq, trains_severity=False)
    # The harness has gated the data; DL-3's own fit guard refuses rows flagged synthetic, so the flag is dropped
    # here for the fit in synthetic mode only (nothing fitted here is ever saved).
    fit_seq = seq.drop(columns=["is_synthetic"]) if proto.mode == "synthetic" else seq
    fit_seq = fit_seq.sort_values(["t", "regulator"]).reset_index(drop=True)
    t0 = pd.Timestamp(cfg["data"]["start"])
    day = pd.Timedelta(days=1)
    if years is None:
        first, last = (t0 + fit_seq["t"].min() * day).year, (t0 + fit_seq["t"].max() * day).year
        years = list(range(first + 1, last + 1))
    deltas, origins, per_origin, skipped = {s: [] for s in POISSON}, [], [], []
    thp_terms, last_branching = [], None
    for y in years:
        a = (pd.Timestamp(f"{y}-01-01") - t0) / day
        b = (pd.Timestamp(f"{y + 1}-01-01") - t0) / day
        train = fit_seq[fit_seq["t"] < a]
        held = fit_seq[(fit_seq["t"] >= a) & (fit_seq["t"] < b)]
        if held.empty:
            skipped.append({"origin": y, "reason": "no held-out events"})
            continue
        try:
            m = dl3.TransformerHawkes(cfg=cfg).fit(train, z, end=a)
        except ValueError as e:
            skipped.append({"origin": y, "reason": f"DL-3 not fitted: {e}"})
            continue
        known = held["regulator"].isin(m.regulators)
        held = held[known]
        if held.empty:
            skipped.append({"origin": y, "reason": "held-out events only from regulators with no training events"})
            continue
        terms, info = m.loglik_terms(pd.concat([train, held]), z, a, b, split="pooled")
        row = {"origin": y, "events": int(len(terms)), "excluded_new_regulator": int((~known).sum()),
               "loglik": {MODEL: info["loglik"]}, "branching": m.branching.get("spectral_radius"),
               "branching_ci95": m.branching.get("ci95"), "flags": m.flags}
        pois = {}
        for s in POISSON:
            pt, ll = _poisson_terms(s, train, terms, m.regulators, m.cov_start, t0, a, b, z)
            pois[s] = pt
            row["loglik"][s] = ll
        thp_terms.append(terms["term"].to_numpy(float))
        for s in POISSON:
            deltas[s].append(terms["term"].to_numpy(float) - pois[s])
        origins += [str(y)] * len(terms)
        per_origin.append(row)
        last_branching = m.branching
        if progress:
            progress(json.dumps({"origin": y, "events": row["events"],
                                 "loglik": {k: round(v, 2) for k, v in row["loglik"].items()}}))
    if not per_origin:
        return {"outcome": "not_testable", "reason": "no origin could be evaluated", "skipped": skipped}
    totals = {s: float(sum(r["loglik"][s] for r in per_origin)) for s in (MODEL, *POISSON)}
    best = max(POISSON, key=lambda s: totals[s])
    return {"delta": np.concatenate(deltas[best]), "origin": np.array(origins), "best_poisson": best,
            "loglik_totals": totals, "per_origin": per_origin, "skipped": skipped, "branching": last_branching}


def _decide(proto: H.Protocol, ev: dict, overdispersion: dict | None) -> dict:
    if "delta" not in ev:
        return ev
    br = ev["branching"] or {}
    res = H.decide_h3(proto, ev["delta"], ev["origin"], float(br.get("spectral_radius", np.inf)),
                      float((br.get("ci95") or [np.inf, np.inf])[1]), overdispersion=overdispersion)
    out = res.as_dict()
    out["details"].update({"best_poisson": ev["best_poisson"], "best_poisson_rule": load_config()["best_poisson"]["rule"],
                           "loglik_totals": ev["loglik_totals"], "per_origin": ev["per_origin"],
                           "skipped_origins": ev["skipped"], "branching_source": load_config()["branching"]["source"],
                           "branching_detail": br})
    return out


def run(proto: H.Protocol, sequences: dict[str, pd.DataFrame], z: pd.DataFrame, years: list[int] | None = None,
        dl3_cfg: dict | None = None, overdispersion: dict | None = None,
        progress: Callable[[str], None] | None = None) -> dict:
    """sequences: {"batch": ..., optionally "jitter": ...}; batch is primary (prereg H3 ties)."""
    if "batch" not in sequences:
        raise ValueError("the primary tie rule is batch (prereg H3)")
    if proto.mode == "real" and not overdispersion:
        raise H.ProtocolError("run the overdispersion prerequisite on real data first (prereg H3)")
    od = overdispersion or {"mode": proto.mode, "note": "not run in a synthetic evaluation"}
    out = {"primary": _decide(proto, evaluate(proto, sequences["batch"], z, years, dl3_cfg, progress), od)}
    if "jitter" in sequences:
        r = _decide(proto, evaluate(proto, sequences["jitter"], z, years, dl3_cfg, progress), od)
        out["sensitivity_jitter"] = {**r, "outcome": f"sensitivity_only ({r.get('outcome')})"}
    out.update(mode=proto.mode, prereg_sha256=proto.sha256)
    return out


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic H3 results are never saved as results")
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


def real_inputs() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    from ..models import dl3
    from . import overdispersion as O

    ev = pd.read_parquet(paths.EVENTS_PARQUET)
    seqs = {t: dl3.event_sequence(ev, ties=t)[0].assign(is_synthetic=False) for t in ("batch", "jitter")}
    if not O.RESULT.exists():
        raise FileNotFoundError(f"{O.RESULT} not found - run `overdispersion --real` first (prereg H3)")
    od = json.loads(O.RESULT.read_text(encoding="utf-8"))
    if od.get("mode") != "real":
        raise ValueError("the saved overdispersion result is not a real run")
    return seqs, dl3.z_panel(), O.summary_for_h3(od)


def readiness() -> dict:
    from . import overdispersion as O
    from . import prereg

    todo = []
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    if not O.RESULT.exists():
        todo.append("overdispersion prerequisite not run on real data (`overdispersion --real`, after sign-off)")
    todo += [x for x in load_config()["before_any_real_run"] if x.startswith("TEAM")]
    return {"ready": not todo, "waiting_for": todo}


def simulate(T: float = 7000.0, n: float = 0.5, seed: int = 1, cfg: dict | None = None):
    """dl3.simulate's known Hawkes process as a flagged synthetic sequence + its z panel (never evidence)."""
    from ..models import dl3

    ev, z, truth = dl3.simulate(T=T, n=n, seed=seed, cfg=cfg)
    return ev.assign(is_synthetic=True), z, truth
