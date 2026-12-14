"""The hypothesis harness: pre-registered decision rules H1-H6c, behind the protocol guard.

    proto = open_protocol("synthetic")    # self-tests: allowed while status is pending; refuses real events
    proto = open_protocol("real")         # real evaluation: lock must match AND status must be 'approved'
    res = decide_h1(proto, y_true, {"DL-1": ..., "TF-IDF+SVM": ...}, model="DL-1")

Every decide_* returns a HypothesisResult whose outcome is one of OUTCOMES - failures and nulls included
(prereg `global.report_nulls`). Thresholds come from the locked YAML; the few that live only in prose are bound by
`BOUND_TEXT` and the harness refuses to start if the prose no longer says them (an amendment must update both).

Synthetic runs never log to MLflow: a run tagged ss.stage=evaluation freezes the protocol (prereg.amend refuses),
so only `log_result` on a REAL result writes that tag.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import metrics as M
from . import prereg
from .splits import post_cutoff
from .stats import holm, kupiec_pof, paired_bootstrap

OUTCOMES = ("supported", "not_supported", "not_testable", "uninformative", "not_decided")
from ..data.schema import UAE_REGULATORS  # noqa: E402  (single source)

# rules that exist only as prose in the YAML: (yaml path, phrase that must appear, value used by this code)
BOUND_TEXT = [
    ("hypotheses.H1.informativeness_rule", "fewer than 3 classes with >= 5 events", (3, 5)),
    ("hypotheses.H2.primary_metric", "tau = 0.99", 0.99),
    ("hypotheses.H2.secondary", "tau = 0.95", 0.95),
    ("hypotheses.H2.decision_rule", "Kupiec POF test at 99% not rejected (alpha = 0.05)", 0.01),
    ("hypotheses.H3.decision_rule", ">= 80% of origins", 0.80),
    ("hypotheses.H3.decision_rule", "branching ratio < 1 with 95% CI upper bound < 1", 1.0),
    ("hypotheses.H4.decision_rule", "CI of each difference entirely below 0", 0.0),
    ("hypotheses.H5.precondition", ">= 30 held-out post-cutoff UAE events", 30),
    ("hypotheses.H5.calibration", "90% severity band", 0.90),
    ("hypotheses.H5.calibration", "non-inferiority margin 10 percentage points", 0.10),
    ("hypotheses.H5.calibration", "fewer than 10 such events", 10),
    ("hypotheses.H5.decision_rule", "Holm-corrected across the three primary metrics", 3),
    ("hypotheses.H6a.decision_rule", "95% bootstrap CI lower bound > 0", 0.0),
    ("hypotheses.H6b.decision_rule", "AUC(terminal delta) - AUC(agreement-only) > 0", 0.0),
    ("hypotheses.H6c.decision_rule", "each with 95% CI lower bound > 0", 0.0),
    ("global.leakage_guards.weak_labels", "never used as TEST labels", None),
]


class ProtocolError(RuntimeError):
    pass


def _get(d: dict, path: str):
    for k in path.split("."):
        d = d[k]
    return d


@dataclass
class Protocol:
    data: dict
    sha256: str
    mode: str                         # "real" | "synthetic"

    @property
    def alpha(self) -> float:
        return float(self.data["global"]["alpha"])

    @property
    def ci_level(self) -> float:
        return float(self.data["global"]["ci_level"])

    @property
    def boot(self) -> dict:
        b = self.data["global"]["bootstrap"]
        if not b.get("paired") or b.get("method") != "percentile":
            raise ProtocolError("this harness implements the paired percentile bootstrap only")
        return {"resamples": int(b["resamples"]), "seed": int(b["seed"]), "ci_level": self.ci_level,
                "alpha": self.alpha}

    @property
    def llm_cutoff(self) -> str | None:
        return self.data["global"]["llm_training_cutoff"]["value"]

    def h(self, hid: str) -> dict:
        return self.data["hypotheses"][hid]


def check_bindings(data: dict) -> list[str]:
    """Phrases the code relies on that the protocol no longer says (empty = bound)."""
    missing = []
    for path, phrase, _ in BOUND_TEXT:
        v = _get(data, path)
        text = " ".join(map(str, v)) if isinstance(v, list) else str(v)
        if phrase not in text:
            missing.append(f"{path}: '{phrase}'")
    w = data["composite_distance_d"]["weights"]
    if abs(sum(w.values()) - 1) > 1e-9:
        missing.append("composite_distance_d.weights must sum to 1")
    return missing


def open_protocol(mode: str) -> Protocol:
    """The only way into the harness. 'real' needs the lock AND status approved; 'synthetic' needs the lock only."""
    if mode not in ("real", "synthetic"):
        raise ProtocolError("mode must be 'real' or 'synthetic'")
    if mode == "real":
        sha = prereg.require_locked()                       # lock matches AND status == approved
    else:
        v = prereg.verify()
        if not v["matches"]:
            raise ProtocolError("preregistration.yaml differs from its lock - the harness will not run on it")
        sha = v["sha256_locked"]
    data = prereg.load()
    missing = check_bindings(data)
    if missing:
        raise ProtocolError("the protocol changed under the harness; update eval/harness.py BOUND_TEXT and its "
                            "tests in the same amendment: " + "; ".join(missing))
    return Protocol(data, sha, mode)


# ----------------------------------------------------------------------------- data guards


def check_data(proto: Protocol, df: pd.DataFrame | None, *, labels_source: Sequence[str] | None = None,
               llm_involved: bool = False, trains_severity: bool = False) -> None:
    """Refuse data the protocol forbids. Synthetic mode accepts only rows marked is_synthetic."""
    if df is not None and "is_synthetic" in df:
        syn = df["is_synthetic"].fillna(False).astype(bool)
        if proto.mode == "synthetic" and not syn.all():
            raise ProtocolError("synthetic mode refuses real events - the team has not signed off the protocol")
        if proto.mode == "real" and syn.any():
            raise ProtocolError("synthetic rows in a real evaluation")
    elif df is not None and proto.mode == "synthetic":
        raise ProtocolError("synthetic mode needs an is_synthetic column marking every row")
    if labels_source is not None and any("weak" in str(s).lower() for s in labels_source):
        raise ProtocolError("weak labels are never TEST labels (prereg global.leakage_guards.weak_labels)")
    if llm_involved and df is not None:
        cut = proto.llm_cutoff
        if not cut:
            raise ProtocolError("LLM-involving test but global.llm_training_cutoff.value is not set")
        bad = ~post_cutoff(df, cut)
        if bad.any():
            raise ProtocolError(f"{int(bad.sum())} event(s) not strictly after the LLM cutoff {cut}")
    if trains_severity and df is not None and "regulator" in df and df["regulator"].isin(UAE_REGULATORS).any():
        raise ProtocolError("UAE events never train or fit a severity tail (L3)")


# ----------------------------------------------------------------------------- results


@dataclass
class HypothesisResult:
    hypothesis: str
    outcome: str
    rule: str
    details: dict = field(default_factory=dict)
    mode: str = "synthetic"
    prereg_sha256: str = ""
    prereg_version: str = ""
    decided_at: str = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))

    def __post_init__(self):
        if self.outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")

    def as_dict(self) -> dict:
        return asdict(self)


def _result(proto: Protocol, hid: str, outcome: str, details: dict, rule: str | None = None) -> HypothesisResult:
    return HypothesisResult(hid, outcome, rule or str(proto.h(hid).get("decision_rule", "")), details, proto.mode,
                            proto.sha256, str(proto.data["protocol"]["version"]))


def log_result(res: HypothesisResult, experiment: str = "scenariosense-evaluation") -> str:
    """Log a REAL result to MLflow (this tag freezes the protocol). Synthetic results are refused."""
    if res.mode != "real":
        raise ProtocolError("synthetic results are never logged as evaluation runs (that would freeze the protocol)")
    import json

    from ..repro import mlflow_setup

    mlflow = mlflow_setup(experiment)
    with mlflow.start_run(run_name=f"{res.hypothesis}-{res.decided_at}") as run:
        mlflow.set_tags({prereg.EVAL_STAGE_TAG[0]: prereg.EVAL_STAGE_TAG[1], "prereg_sha256": res.prereg_sha256,
                         "prereg_version": res.prereg_version, "hypothesis": res.hypothesis, "outcome": res.outcome})
        mlflow.log_text(json.dumps(res.as_dict(), indent=2, default=str), f"{res.hypothesis}.json")
        return run.info.run_id


# ----------------------------------------------------------------------------- helpers


def _codes(*arrays: Sequence[str]) -> tuple[list[np.ndarray], list[str]]:
    labels = sorted(set().union(*map(set, arrays)))
    ix = {k: i for i, k in enumerate(labels)}
    return [np.array([ix[x] for x in a]) for a in arrays], labels


def _macro_f1_codes(t: np.ndarray, p: np.ndarray, classes: np.ndarray, k: int) -> float:
    """Macro-F1 over `classes` (codes) from integer arrays - fast enough for 10,000 paired resamples."""
    tp = np.bincount(t[t == p], minlength=k)
    pred = np.bincount(p, minlength=k)
    true = np.bincount(t, minlength=k)
    denom = pred + true
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1[classes].mean())


def _best(values: dict[str, float], higher_is_better: bool = True) -> tuple[str, float]:
    k = (max if higher_is_better else min)(values, key=values.get)
    return k, values[k]


# ----------------------------------------------------------------------------- H1


def decide_h1(proto: Protocol, y_true: Sequence[str], predictions: dict[str, Sequence[str]], model: str = "DL-1",
              *, test_set: str = "UAE gold") -> HypothesisResult:
    """macroF1(model) - max baseline macroF1, one-sided 95% paired bootstrap lower bound > delta."""
    h = proto.h("H1")
    delta = float(h["delta"])
    inf = M.h1_informativeness(y_true, *_get_bound("hypotheses.H1.informativeness_rule"))
    systems = list(predictions)
    if model not in systems or len(systems) < 2:
        raise ValueError("predictions need the model and at least one baseline")
    arrays, labels = _codes(y_true, *[predictions[s] for s in systems])
    t, preds = arrays[0], dict(zip(systems, arrays[1:]))
    k = len(labels)
    gold_classes_full = np.unique(t)
    point = {s: _macro_f1_codes(t, preds[s], gold_classes_full, k) for s in systems}
    base = [s for s in systems if s != model]

    def stat(idx):
        tt = t[idx]
        cl = np.unique(tt)                       # classes present in this resample's gold set
        m = _macro_f1_codes(tt, preds[model][idx], cl, k)
        return m - max(_macro_f1_codes(tt, preds[b][idx], cl, k) for b in base)

    boot = paired_bootstrap(stat, len(t), **proto.boot)
    details = {"test_set": test_set, "n": len(t), "macro_f1": point, "best_baseline": _best(
        {b: point[b] for b in base})[0], "delta": delta, "bootstrap": boot.as_dict(),
        "informativeness": asdict(inf),
        "per_class_f1": {s: M.per_class_f1(y_true, predictions[s]) for s in systems},
        "accuracy": {s: M.accuracy(y_true, predictions[s]) for s in systems}}
    if not inf.informative and test_set.lower().startswith("uae"):
        details["note"] = ("UAE macro-F1 is UNINFORMATIVE (< 3 classes with >= 5 events): decide H1 on the US gold "
                           "dev subset (held-out years); the UAE result above is descriptive only")
        return _result(proto, "H1", "uninformative", details)
    return _result(proto, "H1", "supported" if boot.one_sided_lower > delta else "not_supported", details)


def _get_bound(path: str):
    return next(v for p, _, v in BOUND_TEXT if p == path)


# ----------------------------------------------------------------------------- H2


def decide_h2(proto: Protocol, y: Sequence[float], q99: dict[str, Sequence[float]], model: str, fold: Sequence,
              *, fold_exceedances: dict, q95: dict[str, Sequence[float]] | None = None) -> HypothesisResult:
    """Relative pinball-loss improvement at tau=0.99 vs the best comparator (CI lower bound > 0) AND Kupiec POF at
    99% not rejected on pooled held-out folds. Folds with < min_exceedances training exceedances are excluded."""
    h = proto.h("H2")
    min_exc = int(h["min_exceedances"])
    y, fold = np.asarray(y, float), np.asarray(fold)
    keep_folds = {f for f, n in fold_exceedances.items() if n >= min_exc}
    dropped = sorted(map(str, set(fold_exceedances) - keep_folds))
    m = np.isin(fold, list(keep_folds))
    if m.sum() < 2:
        return _result(proto, "H2", "not_testable", {"insufficient_tail_data_folds": dropped,
                                                     "reason": f"no fold has >= {min_exc} training exceedances"})
    y, fold = y[m], fold[m]
    q = {s: np.asarray(v, float)[m] for s, v in q99.items()}
    comps = [s for s in q if s != model]
    tau = _get_bound("hypotheses.H2.primary_metric")

    def loss(s, idx):
        return M.pinball_loss(y[idx], q[s][idx], tau)

    def stat(idx):
        best = min(loss(c, idx) for c in comps)
        return (best - loss(model, idx)) / best if best > 0 else np.nan

    boot = paired_bootstrap(stat, len(y), strata=fold, **proto.boot)
    exc, n = M.var_exceedances(y, q[model])
    kup = kupiec_pof(exc, n, p=_get_bound("hypotheses.H2.decision_rule"))
    all_idx = np.arange(len(y))
    details = {"n": int(n), "folds_used": sorted(map(str, keep_folds)), "insufficient_tail_data_folds": dropped,
               "pinball_0.99": {s: loss(s, all_idx) for s in q}, "relative_improvement": boot.as_dict(),
               "kupiec_99": kup}
    if q95 is not None:
        details["pinball_0.95"] = {s: M.pinball_loss(y, np.asarray(v, float)[m], _get_bound(
            "hypotheses.H2.secondary")) for s, v in q95.items()}
    ok = boot.ci_low > 0 and kup["p_value"] >= proto.alpha
    return _result(proto, "H2", "supported" if ok else "not_supported", details)


# ----------------------------------------------------------------------------- H3


def decide_h3(proto: Protocol, delta_loglik: Sequence[float], origin: Sequence, branching_ratio: float,
              branching_ci_high: float, *, overdispersion: dict | None = None) -> HypothesisResult:
    """delta = per-event held-out log-lik (THP) - (best Poisson). Supported iff mean delta > 0 in >= 80% of origins
    AND pooled bootstrap 95% CI lower bound > 0 AND branching ratio < 1 with CI upper bound < 1."""
    d, origin = np.asarray(delta_loglik, float), np.asarray(origin)
    per_origin = {str(o): float(d[origin == o].mean()) for o in dict.fromkeys(origin.tolist())}
    share = float(np.mean([v > 0 for v in per_origin.values()]))
    boot = paired_bootstrap(lambda idx: float(d[idx].mean()), len(d), strata=origin, **proto.boot)
    need = _get_bound("hypotheses.H3.decision_rule")
    ok = share >= need and boot.ci_low > 0 and branching_ratio < 1 and branching_ci_high < 1
    details = {"per_origin_mean_delta": per_origin, "share_origins_positive": share, "pooled": boot.as_dict(),
               "branching_ratio": branching_ratio, "branching_ci_high": branching_ci_high,
               "overdispersion_prerequisite": overdispersion or "NOT RUN - must be reported (prereg H3)"}
    return _result(proto, "H3", "supported" if ok else "not_supported", details)


# ----------------------------------------------------------------------------- H4


def decide_h4(proto: Protocol, realised: Sequence[str], predicted_mix: dict[str, Sequence[float]],
              classes: Sequence[str], model: str = "reweighted") -> HypothesisResult:
    """JSD(model mix, realised mix) - JSD(comparator, realised) has its whole 95% CI below 0, for EACH comparator."""
    codes = np.array([list(classes).index(x) for x in realised])
    k = len(classes)
    pm = {s: np.asarray(v, float) for s, v in predicted_mix.items()}

    def realised_mix(idx):
        return np.bincount(codes[idx], minlength=k).astype(float)

    full = realised_mix(np.arange(len(codes)))
    comps = [s for s in pm if s != model]
    out, ok = {}, True
    for c in comps:
        b = paired_bootstrap(lambda idx, c=c: M.jsd(pm[model], realised_mix(idx)) - M.jsd(pm[c], realised_mix(idx)),
                             len(codes), **proto.boot)
        out[c] = b.as_dict()
        ok &= b.ci_high < 0
    details = {"n": len(codes), "jsd": {s: M.jsd(v, full) for s, v in pm.items()}, "difference_vs": out}
    return _result(proto, "H4", "supported" if ok else "not_supported", details)


# ----------------------------------------------------------------------------- H5


def decide_h5(proto: Protocol, events: pd.DataFrame, per_event: dict[str, dict[str, Sequence[float]]],
              model: str = "ScenarioSense", *, coverage: dict[str, Sequence[bool]] | None = None) -> HypothesisResult:
    """per_event[metric][system] = per-event score (NaN where not scorable, e.g. empty gold set).
    Primary metrics: completeness, traceability, regulatory_fit; pipeline - best comparator, one-sided paired
    bootstrap, Holm across the three. coverage[system] = per-event 'amount inside the 90% band' (events with a
    known amount only); non-inferiority: |cov - 0.90| no worse than the best comparator by more than 10 pp."""
    n_min = _get_bound("hypotheses.H5.precondition")
    check_data(proto, events, llm_involved=True)
    if len(events) < n_min:
        return _result(proto, "H5", "not_testable", {"n_events": len(events),
                                                     "reason": f"fewer than {n_min} held-out post-cutoff events"})
    pvals, details = {}, {"n_events": len(events), "metrics": {}}
    for metric in ("completeness", "traceability", "regulatory_fit"):
        s = {k: np.asarray(v, float) for k, v in per_event[metric].items()}
        comps = [k for k in s if k != model]

        def stat(idx, s=s, comps=comps):
            return np.nanmean(s[model][idx]) - max(np.nanmean(s[c][idx]) for c in comps)

        b = paired_bootstrap(stat, len(events), **proto.boot)
        pvals[metric] = b.p_one_sided
        details["metrics"][metric] = {"means": {k: float(np.nanmean(v)) for k, v in s.items()},
                                      "scored_events": {k: int(np.isfinite(v).sum()) for k, v in s.items()},
                                      "bootstrap": b.as_dict()}
    hl = holm(pvals, proto.alpha)
    details["holm"] = hl
    primary_ok = all(v["reject"] for v in hl.values())
    cal = [v for path, _, v in BOUND_TEXT if path == "hypotheses.H5.calibration"]
    target, margin, min_cal = cal            # 0.90 band, 10 pp margin, >= 10 events
    cal_state = "not_assessable"
    if coverage is not None:
        cov = {k: np.asarray(v, float) for k, v in coverage.items()}
        n_cal = len(next(iter(cov.values())))
        if n_cal >= min_cal:
            comps = [k for k in cov if k != model]

            def cal_stat(idx):
                err = {k: abs(cov[k][idx].mean() - target) for k in cov}
                return err[model] - min(err[c] for c in comps)        # > 0 = model worse calibrated

            # one-sided non-inferiority: the (1 - alpha) UPPER bound of (model error - best comparator error) < margin
            neg = paired_bootstrap(lambda idx: -cal_stat(idx), n_cal, **proto.boot)
            upper = -neg.one_sided_lower
            cal_state = "non_inferior" if upper < margin else "inferior"
            details["calibration"] = {"coverage": {k: float(v.mean()) for k, v in cov.items()}, "n": n_cal,
                                      "estimate_error_difference": -neg.estimate, "one_sided_upper": upper,
                                      "margin": margin, "target_coverage": target}
        else:
            details["calibration"] = {"n": n_cal, "reason": f"fewer than {min_cal} events with known amounts"}
    details["calibration_state"] = cal_state
    if not primary_ok:
        outcome = "not_supported"
    elif cal_state == "non_inferior":
        outcome = "supported"
    elif cal_state == "inferior":
        outcome = "not_supported"
    else:
        outcome = "not_decided"
        details["note"] = ("primary metrics pass but calibration is NOT ASSESSABLE; the protocol says non-inferiority "
                           "'must hold' and does not say what happens when it cannot be assessed - a team decision")
    return _result(proto, "H5", outcome, details)


# ----------------------------------------------------------------------------- H6


def _delta_vs_best(proto, scores: dict[str, np.ndarray], model: str, comps: list[str]):
    def stat(idx):
        return np.nanmean(scores[model][idx]) - max(np.nanmean(scores[c][idx]) for c in comps)

    return paired_bootstrap(stat, len(scores[model]), **proto.boot)


def decide_h6a(proto: Protocol, completeness: dict[str, Sequence[float]], stability: dict[str, Sequence[float]],
               model: str = "7-agent") -> HypothesisResult:
    """Both delta-recall and delta-stability (vs the best comparator) have a 95% CI lower bound > 0."""
    c = {k: np.asarray(v, float) for k, v in completeness.items()}
    s = {k: np.asarray(v, float) for k, v in stability.items()}
    comps = [k for k in c if k != model]
    bc, bs = _delta_vs_best(proto, c, model, comps), _delta_vs_best(proto, s, model, comps)
    ok = bc.ci_low > 0 and bs.ci_low > 0
    return _result(proto, "H6a", "supported" if ok else "not_supported",
                   {"completeness": bc.as_dict(), "stability": bs.as_dict(), "comparators": comps})


def decide_h6b(proto: Protocol, injected: Sequence[int], terminal_delta: Sequence[float],
               agreement: Sequence[float]) -> HypothesisResult:
    """AUC(terminal delta) - AUC(agreement-only) has a 95% CI lower bound > 0. Higher delta = more fragile; higher
    agreement = less fragile, so the agreement-only score enters as (1 - agreement)."""
    y = np.asarray(injected, int)
    d, a = np.asarray(terminal_delta, float), 1 - np.asarray(agreement, float)
    design = {"cases": len(y), "injected": int(y.sum()), "controls": int((1 - y).sum())}

    def stat(idx):
        if len(set(y[idx])) < 2:
            return np.nan
        return M.roc_auc(y[idx], d[idx]) - M.roc_auc(y[idx], a[idx])

    b = paired_bootstrap(stat, len(y), **proto.boot)
    details = {"auc_delta": M.roc_auc(y, d), "auc_agreement_only": M.roc_auc(y, a), "difference": b.as_dict(),
               "design": design}
    if design != {"cases": 60, "injected": 30, "controls": 30}:
        details["design_deviation"] = "pre-registered design is 60 cases (30 injected + 30 controls)"
    return _result(proto, "H6b", "supported" if b.ci_low > 0 else "not_supported", details)


def decide_h6c(proto: Protocol, completeness: dict[str, Sequence[float]], stability: dict[str, Sequence[float]],
               three: str = "3-agent", seven: str = "7-agent", single: str = "single LLM") -> HypothesisResult:
    """On H6a metrics: 3-agent > single LLM AND 7-agent > 3-agent, each with a 95% CI lower bound > 0."""
    out, ok = {}, True
    for name, scores in (("completeness", completeness), ("stability", stability)):
        s = {k: np.asarray(v, float) for k, v in scores.items()}
        for hi, lo in ((three, single), (seven, three)):
            b = paired_bootstrap(lambda idx, s=s, hi=hi, lo=lo: np.nanmean(s[hi][idx]) - np.nanmean(s[lo][idx]),
                                 len(s[hi]), **proto.boot)
            out[f"{name}: {hi} - {lo}"] = b.as_dict()
            ok &= b.ci_low > 0
    return _result(proto, "H6c", "supported" if ok else "not_supported", out)
