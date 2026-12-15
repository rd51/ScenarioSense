"""H2 evaluation runner: DL-2 (neural conditional GPD) against its three pre-registered tail comparators
(config/h2_eval.yaml).

The decision is `harness.decide_h2`: relative pinball-loss improvement at tau = 0.99 vs the best comparator (95%
bootstrap CI lower bound > 0, stratified by fold) AND Kupiec POF at 99% not rejected, pooled over held-out folds;
folds with < 50 training exceedances are excluded as 'insufficient tail data'. This module assembles the folds and
the four models:
  * annual rolling-origin folds with group-by-institution (eval.splits);
  * every model fitted on the same training fold at the same threshold (the fold's own 90th percentile);
  * the comparators see DL-2's covariates with DL-2's missing-value rule (fold median + a missing indicator);
  * the 85th / 95th percentile thresholds as sensitivity, never decisive.

A real run needs the approved protocol and DL-1 predictions for the Basel L1 covariate. Synthetic runs exercise the
code and are never saved or logged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from . import harness as H
from .splits import rolling_origin_folds

CONFIG = paths.CONFIG_DIR / "h2_eval.yaml"
REPORT = paths.ROOT / "reports" / "h2_result.json"
MODEL = "DL-2"
COMPARATORS = ("unconditional GPD", "GAM-GPD", "gbex")


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _features() -> tuple[list[str], list[str]]:
    from ..models import dl2

    f = dl2.load_config()["features"]
    return list(f["categorical"]), list(f["macro"]["series"])


# ============================================================================= models behind one interface


@dataclass
class TailModel:
    """fit(y, X, dates, regulators) / quantile(tau, X) for any of the four models. `kind`: dl2 | unconditional |
    covariate (GAM-GPD, gbex: they get the comparator design from `comparator_design`)."""
    model: object
    kind: str

    def fit(self, y, X: pd.DataFrame, dates, regulators):
        if self.kind == "dl2":
            self.model.fit(y, X, dates, regulators)
        elif self.kind == "unconditional":
            self.model.fit(y, regulators)
        else:
            self.model.fit(y, X, regulators)
        return self

    def quantile(self, tau: float, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "unconditional":
            return self.model.quantile(tau, len(X))
        return np.asarray(self.model.quantile(tau, X), float)

    @property
    def n_exceed(self) -> int:
        return int(self.model.n_exceed)

    @property
    def flags(self) -> list:
        return list(getattr(self.model, "flags", []) or [])


Factory = Callable[[float], TailModel]


def default_factories(dl2_cfg: dict | None = None) -> dict[str, Factory]:
    from ..baselines.tail import GamGPD, GbexGPD, UnconditionalGPD
    from ..models import dl2

    cat, num = _features()
    ccat = cat + [f"{s}_missing" for s in num]
    return {
        MODEL: lambda q: TailModel(dl2.NeuralGPD(cfg=dl2_cfg or dl2.load_config(), threshold_quantile=q), "dl2"),
        "unconditional GPD": lambda q: TailModel(UnconditionalGPD(threshold_quantile=q), "unconditional"),
        "GAM-GPD": lambda q: TailModel(GamGPD(numeric=num, categorical=ccat, threshold_quantile=q), "covariate"),
        "gbex": lambda q: TailModel(GbexGPD(numeric=num, categorical=ccat, threshold_quantile=q), "covariate"),
    }


def comparator_design(train: pd.DataFrame, test: pd.DataFrame, numeric: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DL-2's missing-value rule for the comparators: training-fold median + a categorical `<series>_missing`."""
    tr, te = train.copy(), test.copy()
    for s in numeric:
        med = pd.to_numeric(tr[s], errors="coerce").median()
        med = 0.0 if pd.isna(med) else float(med)
        for d in (tr, te):
            v = pd.to_numeric(d[s], errors="coerce")
            d[f"{s}_missing"] = np.where(v.isna(), "missing", "present")
            d[s] = v.fillna(med)
    return tr, te


# ============================================================================= evaluation


def evaluate(proto: H.Protocol, frame: pd.DataFrame, threshold: float, factories: dict[str, Factory] | None = None,
             origins: list[int] | None = None, progress: Callable[[str], None] | None = None) -> dict:
    """All folds at one threshold -> decide_h2 + per-fold provenance."""
    factories = factories or default_factories()
    if set(factories) != {MODEL, *COMPARATORS}:
        raise ValueError(f"H2 needs exactly {[MODEL, *COMPARATORS]}; got {sorted(factories)}")
    H.check_data(proto, frame, trains_severity=True)
    cat, num = _features()
    if proto.mode == "real" and ("basel_L1_dl1" not in frame or frame["basel_L1_dl1"].isna().all()):
        raise H.ProtocolError("no DL-1 predictions for the Basel L1 covariate: not reportable as H2 "
                              "(config/h2_eval.yaml dl1_covariate)")
    min_exc = int(proto.h("H2")["min_exceedances"])
    frame = frame.reset_index(drop=True)
    folds = rolling_origin_folds(frame, origins, group_col="entity", named_col="entity_is_named")
    ys, fids, q99 = [], [], {s: [] for s in factories}
    q95 = {s: [] for s in factories}
    exc, fold_info, failed = {}, [], []
    for f in folds:
        fid = str(f.origin.year)
        tr, te = frame.iloc[f.train], frame.iloc[f.test]
        ytr = tr["y"].to_numpy(float)
        n_exc = int((ytr > np.quantile(ytr, threshold)).sum()) if len(ytr) else 0
        info = {"fold": fid, **f.summary(), "n_exceed": n_exc}
        if n_exc < min_exc:
            exc[fid] = n_exc
            fold_info.append({**info, "status": "insufficient tail data"})
            ys += te["y"].tolist()
            fids += [fid] * len(te)
            for s in factories:
                q99[s] += [np.nan] * len(te)
                q95[s] += [np.nan] * len(te)
            continue
        X_tr, X_te = tr[cat + num], te[cat + num]
        C_tr, C_te = comparator_design(X_tr, X_te, num)
        got99, got95, flags = {}, {}, {}
        try:
            for s, fac in factories.items():
                m = fac(threshold)
                cov = (X_tr, X_te) if m.kind == "dl2" else (C_tr, C_te)
                m.fit(ytr, cov[0], tr["action_date"], tr["regulator"])
                got99[s], got95[s] = m.quantile(0.99, cov[1]), m.quantile(0.95, cov[1])
                flags[s] = m.flags
                if not np.isfinite(got99[s]).all():
                    raise ValueError(f"{s}: non-finite quantiles")
        except Exception as e:  # noqa: BLE001 - a failed fit is reported, and its fold leaves the comparison
            failed.append({"fold": fid, "error": f"{type(e).__name__}: {e}"})
            fold_info.append({**info, "status": "failed", "error": f"{type(e).__name__}: {e}"})
            continue
        exc[fid] = n_exc
        ys += te["y"].tolist()
        fids += [fid] * len(te)
        for s in factories:
            q99[s] += list(got99[s])
            q95[s] += list(got95[s])
        fold_info.append({**info, "status": "used", "flags": {s: v for s, v in flags.items() if v}})
        if progress:
            progress(json.dumps({"threshold": threshold, "fold": fid, "n_test": len(te), "n_exceed": n_exc}))
    if not ys:
        return {"outcome": "not_testable", "threshold": threshold, "folds": fold_info, "failed_folds": failed,
                "reason": "no fold has a test set"}
    res = H.decide_h2(proto, ys, q99, MODEL, fids, fold_exceedances=exc, q95=q95)
    out = res.as_dict()
    out["details"].update({"threshold_quantile": threshold, "folds": fold_info, "failed_folds": failed})
    return out


def run(proto: H.Protocol, frame: pd.DataFrame, factories: dict[str, Factory] | None = None,
        origins: list[int] | None = None, progress: Callable[[str], None] | None = None) -> dict:
    cfg = load_config()["thresholds"]
    out = {"primary": evaluate(proto, frame, cfg["primary"], factories, origins, progress)}
    out["sensitivity"] = {}
    for t in cfg["sensitivity"]:
        r = evaluate(proto, frame, t, factories, origins, progress)
        out["sensitivity"][str(t)] = {**r, "outcome": f"sensitivity_only ({r.get('outcome')})"}
    out.update(mode=proto.mode, prereg_sha256=proto.sha256, n_rows=len(frame))
    return out


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic H2 results are never saved as results")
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


def dl1_labels(events: pd.DataFrame, run_dir: Path | None = None) -> dict[str, str]:
    """DL-1's Basel L1 prediction per US event, from the published description (config dl1_covariate.input)."""
    from ..models import dl1
    from .h1 import latest_dl1_run

    run_dir = run_dir or latest_dl1_run()
    cfg = dl1.load_config()
    factory, tok = dl1.pretrained(cfg)
    m = dl1.DL1.load(run_dir, factory, tok, cfg)
    desc = events["description"].fillna("").astype(str).tolist()
    return dict(zip(events["event_id"], m.predict(desc, desc)))


def real_frame(dl1_pred: dict[str, str] | None) -> tuple[pd.DataFrame, dict]:
    from ..models import dl2

    ev = pd.read_parquet(paths.EVENTS_PARQUET)
    frame, info = dl2.severity_frame(ev, dl1_pred=dl1_pred)
    extra = ev[["event_id", "entity", "entity_is_named", "date_precision"]]
    frame = frame.merge(extra, on="event_id", how="left").assign(is_synthetic=False)
    return frame, info


def readiness() -> dict:
    """What a real H2 run still waits for. Reads files only; runs nothing."""
    from . import prereg
    from .h1 import latest_dl1_run

    todo = []
    try:
        run_dir = latest_dl1_run().name
    except FileNotFoundError as e:
        run_dir = None
        todo.append(f"DL-1: {e}")
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    todo += [x for x in load_config()["before_any_real_run"] if not x.startswith("a full DL-1 run")]
    return {"ready": not todo, "waiting_for": todo, "dl1_run": run_dir}


# ============================================================================= simulation


def simulate(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """dl2.simulate's known conditional tail as an H2 frame (synthetic; never data/raw, never evidence)."""
    from ..models import dl2

    y, X, dates, _ = dl2.simulate(n, seed)
    rng = np.random.default_rng(seed + 1)
    return X.assign(y=y, action_date=dates.to_numpy(), event_id=[f"SIM-{i}" for i in range(n)],
                    entity=[f"Bank {k}" for k in rng.integers(0, 400, n)], entity_is_named=True,
                    date_precision="day", is_synthetic=True)
