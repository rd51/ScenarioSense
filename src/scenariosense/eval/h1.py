"""H1 evaluation runner: DL-1 against its four pre-registered baselines (config/h1_eval.yaml).

The decision itself is `harness.decide_h1` (macro-F1 over the gold classes, one-sided 95% paired bootstrap of
DL-1 minus the best baseline, delta 0.03, the informativeness rule). This module only assembles what it needs:
  * the UAE gold test set, with the same input text for every system;
  * predictions from the five systems, the two LLMs on post-cutoff events only (prereg global.llm_training_cutoff);
  * the primary comparison on the post-cutoff subset - the only set on which all five may run - and a descriptive
    comparison of DL-1 with the lexical baselines on the full set (config llm_cutoff_scope: a team DECISION);
  * the secondary metrics (per-class F1, accuracy, ECE where a system gives probabilities or a confidence).

A real run needs the approved protocol (harness.open_protocol("real")). Synthetic runs exercise the code and are
never saved or logged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..data.basel import BASEL_L1
from . import harness as H
from . import metrics as M
from .splits import post_cutoff

CONFIG = paths.CONFIG_DIR / "h1_eval.yaml"
REPORT = paths.ROOT / "reports" / "h1_result.json"
MODEL = "DL-1"
LLM_SYSTEMS = ("LLM zero-shot", "LLM few-shot")
LEXICAL = ("TF-IDF+SVM", "ComplementNB")
MIN_DOC_CHARS = 500


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@dataclass
class Prediction:
    labels: list[str]
    proba: np.ndarray | None = None            # (n, 7) in BASEL_L1 order, for systems with class probabilities
    confidence: list[float | None] | None = None   # a stated confidence for the system's own label (LLMs)
    meta: dict = field(default_factory=dict)


Predictor = Callable[[H.Protocol, pd.DataFrame], Prediction]


# ============================================================================= test set


def test_frame(gold: pd.DataFrame | None = None, queue: pd.DataFrame | None = None,
               events: pd.DataFrame | None = None) -> pd.DataFrame:
    """UAE gold rows with the input text every system reads (title = description; text = the decision document
    when it has >= 500 characters, else the description)."""
    from ..data import annotation as A

    if gold is None:
        if not A.GOLD_PARQUET.exists():
            raise FileNotFoundError(f"{A.GOLD_PARQUET} not found - finalise the UAE gold labels first "
                                    "(annotate check / agreement / finalise)")
        gold = pd.read_parquet(A.GOLD_PARQUET)
    q = A.load_queue() if queue is None else queue
    ev = pd.read_parquet(paths.EVENTS_PARQUET, columns=["event_id", "date_precision"]) if events is None else events
    df = gold.merge(q[["event_id", "description", "document_text_file"]], on="event_id", how="left")
    df = df.merge(ev[["event_id", "date_precision"]], on="event_id", how="left")

    def doc(row) -> str:
        f = str(row.get("document_text_file") or "").strip()
        p = paths.ROOT / f if f else None
        t = p.read_text(encoding="utf-8", errors="ignore") if p is not None and p.is_file() else ""
        return t if len(t) >= MIN_DOC_CHARS else str(row.get("description") or "")

    return pd.DataFrame({
        "event_id": df["event_id"], "regulator": df["regulator"], "action_date": pd.to_datetime(df["action_date"]),
        "date_precision": df["date_precision"].fillna("day"), "title": df["description"].fillna("").astype(str),
        "text": [doc(r) for _, r in df.iterrows()], "label": df["gold_basel_L1"],
        "labels_source": df["labels_source"], "is_synthetic": False})


def joined(df: pd.DataFrame) -> list[str]:
    return (df["title"].astype(str) + "\n" + df["text"].astype(str)).tolist()


# ============================================================================= evaluation


def _ece(pred: Prediction, y: list[str]) -> dict:
    if pred.proba is not None:
        idx = [list(BASEL_L1).index(c) if c in BASEL_L1 else -1 for c in y]
        return {"ece": round(M.expected_calibration_error(pred.proba, idx), 4), "from": "class probabilities"}
    if pred.confidence is not None:
        ok = [i for i, c in enumerate(pred.confidence) if c is not None]
        if not ok:
            return {"ece": None, "from": "no valid confidence"}
        return {"ece": round(M.top_label_ece([pred.confidence[i] for i in ok],
                                             [pred.labels[i] == y[i] for i in ok]), 4),
                "from": "stated confidence (top-label)", "excluded_without_confidence": len(y) - len(ok)}
    return {"ece": None, "from": "not available - the system gives no calibrated probabilities"}


def _subset(p: Prediction, mask: np.ndarray) -> Prediction:
    return Prediction([lab for lab, m in zip(p.labels, mask) if m], None if p.proba is None else p.proba[mask],
                      None if p.confidence is None else [c for c, m in zip(p.confidence, mask) if m], p.meta)


def run(proto: H.Protocol, test: pd.DataFrame, predictors: dict[str, Predictor]) -> dict:
    """Predict with every system, decide H1 on the configured primary scope, add the descriptive full-set
    comparison and the secondary metrics."""
    cfg = load_config()
    missing = {MODEL, *LEXICAL, *LLM_SYSTEMS} - set(predictors)
    if missing:
        raise ValueError(f"H1 needs all five systems; missing {sorted(missing)}")
    H.check_data(proto, test, labels_source=test["labels_source"].unique().tolist())
    if cfg["llm_cutoff_scope"]["primary"] != "post_cutoff":
        raise H.ProtocolError("only llm_cutoff_scope.primary = post_cutoff is implemented")
    post = post_cutoff(test, proto.llm_cutoff).to_numpy()
    y = test["label"].tolist()
    preds: dict[str, Prediction] = {}
    for s in (MODEL, *LEXICAL):
        preds[s] = predictors[s](proto, test)
    for s in LLM_SYSTEMS:                      # the LLMs never see a pre-cutoff event
        preds[s] = predictors[s](proto, test[post].reset_index(drop=True))
    for s, p in preds.items():
        want = int(post.sum()) if s in LLM_SYSTEMS else len(test)
        if len(p.labels) != want:
            raise ValueError(f"{s} returned {len(p.labels)} labels for {want} events")
    full = {s: p for s, p in preds.items() if s not in LLM_SYSTEMS}
    on_post = {s: (p if s in LLM_SYSTEMS else _subset(p, post)) for s, p in preds.items()}
    y_post = [v for v, m in zip(y, post) if m]
    out = {"scope": {"primary": "post_cutoff", "llm_cutoff": proto.llm_cutoff, "n_all": len(test),
                     "n_post_cutoff": len(y_post), "decision_note": cfg["llm_cutoff_scope"]["why"].strip()}}
    if not y_post:
        out["primary"] = {"outcome": "not_testable", "note": "no gold event after the LLM cutoff"}
    else:
        res = H.decide_h1(proto, y_post, {s: p.labels for s, p in on_post.items()}, MODEL,
                          test_set="UAE gold, post-cutoff")
        out["primary"] = res.as_dict()
        if res.outcome == "uninformative":
            yrs = cfg["fallback"]["us_dev_holdout_years"]
            out["fallback"] = ({"status": "NOT RUNNABLE", "why": "the team has not fixed the US dev subset's "
                                "held-out years (config/h1_eval.yaml fallback.us_dev_holdout_years)"}
                               if not yrs else {"status": "configured", "years": yrs,
                                                "note": "run the US dev evaluation separately"})
    desc = H.decide_h1(proto, y, {s: p.labels for s, p in full.items()}, MODEL, test_set="UAE gold, full set")
    out["descriptive_full_set"] = {**desc.as_dict(), "outcome": "descriptive_only",
                                   "systems": list(full), "note": cfg["llm_cutoff_scope"]["descriptive"]}
    out["secondary"] = {
        "post_cutoff": {s: {"accuracy": round(M.accuracy(y_post, p.labels), 4), **_ece(p, y_post)}
                        for s, p in on_post.items()} if y_post else {},
        "full_set": {s: {"accuracy": round(M.accuracy(y, p.labels), 4), **_ece(p, y)} for s, p in full.items()}}
    out["systems_meta"] = {s: p.meta for s, p in preds.items()}
    out["mode"], out["prereg_sha256"] = proto.mode, proto.sha256
    return out


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic H1 results are never saved as results")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return REPORT


def log(result: dict) -> str:
    """Log the primary decision to MLflow as an evaluation run (this freezes the protocol)."""
    p = result["primary"]
    if "hypothesis" not in p:
        raise ValueError(f"nothing to log: primary outcome {p.get('outcome')}")
    res = H.HypothesisResult(**{k: p[k] for k in ("hypothesis", "outcome", "rule", "details", "mode",
                                                  "prereg_sha256", "prereg_version", "decided_at")})
    return H.log_result(res)


def readiness() -> dict:
    """What a real H1 run still waits for - inputs, team decisions, sign-off. Reads files only; runs nothing."""
    from ..data import annotation as A
    from ..data import translate as T
    from . import prereg

    cfg, todo = load_config(), []
    gold = A.GOLD_PARQUET.exists()
    n_gold = n_post = None
    if gold:
        g = pd.read_parquet(A.GOLD_PARQUET, columns=["action_date"])
        n_gold = len(g)
        n_post = int((pd.to_datetime(g["action_date"]) > pd.Timestamp(H.open_protocol("synthetic").llm_cutoff)).sum())
    else:
        todo.append("UAE gold labels: finalise them (annotate check / agreement / finalise)")
    try:
        run = latest_dl1_run().name
    except FileNotFoundError as e:
        run = None
        todo.append(f"DL-1: {e}")
    if not T.OUT.exists():
        todo.append("P-COLD translation incomplete (lexical baselines train on it): `translate pcold`")
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    todo += [x for x in cfg["before_any_real_run"] if x.startswith("TEAM")]
    return {"ready": not todo, "waiting_for": todo, "uae_gold_rows": n_gold, "uae_gold_post_cutoff": n_post,
            "dl1_run": run, "primary_scope": cfg["llm_cutoff_scope"]["primary"]}


# ============================================================================= the real systems


def latest_dl1_run(root: Path | None = None) -> Path:
    from ..models import dl1

    cfg = dl1.load_config()
    root = root or paths.ROOT / cfg["outputs"]["artifacts_dir"]
    sha = dl1.config_sha256()
    runs = []
    for d in sorted(root.glob("*-full")):
        m = d / dl1.META
        if m.is_file() and json.loads(m.read_text(encoding="utf-8")).get("dl1_config_sha256") == sha:
            runs.append(d)
    if not runs:
        raise FileNotFoundError(f"no full DL-1 run under {root} for the current config/dl1.yaml "
                                f"({sha[:12]}) - run `dl1 train` first (smoke runs are never evaluated)")
    return runs[-1]


def build_predictors(client, dl1_run: Path | None = None) -> dict[str, Predictor]:
    """The five real systems. Lexical baselines need the complete P-COLD translation (translate-train)."""
    from ..baselines.llm_text import LLMClassifier
    from ..baselines.text import TextBaseline
    from ..data import translate as T
    from ..models import dl1

    if not T.OUT.exists():
        raise FileNotFoundError(f"{T.OUT} not found - the P-COLD translation is incomplete (`translate pcold`)")
    tr = pd.read_parquet(T.OUT)
    tr_en = tr.assign(x=tr["title_en"].astype(str) + "\n" + tr["text_en"].astype(str))
    a, b = tr_en[tr_en["split"] == "train"], tr_en[tr_en["split"] == "val"]
    run_dir = dl1_run or latest_dl1_run()
    cfg = dl1.load_config()
    factory, tok = dl1.pretrained(cfg)
    model = dl1.DL1.load(run_dir, factory, tok, cfg)

    def dl1_pred(proto, df):
        proba = model.predict_proba(df["title"].tolist(), df["text"].tolist())
        return Prediction([model.classes[i] for i in proba.argmax(1)], proba, None, {"run": run_dir.name})

    def lexical(kind):
        m = TextBaseline(kind).fit(a["x"], a["basel_L1_label"], b["x"], b["basel_L1_label"])

        def pred(proto, df):
            return Prediction(list(m.predict(joined(df))), None, None,
                              {"chosen": m.chosen, "config_sha256": m.config_sha256})
        return pred

    native = tr[tr["split"] == "train"]

    def llm(mode):
        c = LLMClassifier(client, mode).fit((native["title"].astype(str) + "\n" + native["text"].astype(str)).tolist(),
                                            native["basel_L1_label"].tolist())

        def pred(proto, df):
            r = c.predict(proto, df.assign(text=joined(df)), labels_source=df["labels_source"].unique().tolist())
            return Prediction(r.labels, None, r.confidences, {"prompt": r.prompt, "prompt_sha256": r.prompt_sha256,
                                                              "n_invalid": r.n_invalid})
        return pred

    return {MODEL: dl1_pred, "TF-IDF+SVM": lexical("svm"), "ComplementNB": lexical("cnb"),
            "LLM zero-shot": llm("zero"), "LLM few-shot": llm("few")}


# ============================================================================= simulation


def simulate(n: int = 240, seed: int = 0, post_share: float = 0.5,
             mix: dict[str, float] | None = None) -> pd.DataFrame:
    """Synthetic UAE-like gold rows (CPBP-heavy, as the prereg warns), half after the LLM cutoff. Test data only."""
    rng = np.random.default_rng(seed)
    mix = mix or {"CPBP": 0.55, "EDPM": 0.2, "IF": 0.1, "BDSF": 0.08, "EF": 0.07}
    labs = rng.choice(list(mix), size=n, p=np.array(list(mix.values())) / sum(mix.values()))
    post = rng.random(n) < post_share
    dates = [pd.Timestamp("2025-03-01") + pd.Timedelta(days=int(d)) if p else
             pd.Timestamp("2019-01-01") + pd.Timedelta(days=int(d)) for p, d in zip(post, rng.integers(0, 600, n))]
    return pd.DataFrame({"event_id": [f"SIM-{i}" for i in range(n)], "regulator": "SYN", "action_date": dates,
                         "date_precision": "day", "title": [f"synthetic action {i}" for i in range(n)],
                         "text": [f"synthetic {c} case" for c in labs], "label": labs,
                         "labels_source": "synthetic_gold", "is_synthetic": True})
