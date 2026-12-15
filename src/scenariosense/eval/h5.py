"""H5 evaluation runner: ScenarioSense cards against the expert checklist, the single LLM and LLM + raw retrieval
(config/h5_eval.yaml).

The decision is `harness.decide_h5` (>= 30 held-out post-cutoff UAE gold events; completeness, traceability and
regulatory fit by one-sided paired bootstrap, Holm across the three; calibration non-inferiority on the 90% band).
This module turns the four systems' cards into the per-event scores it needs:
  * `normalise` reads each card type into one record: failure-path statements, articles, claims with their cited
    source, the severity band;
  * a BLINDED sheet goes to the annotator: every failure-path statement (from every system) is coded, every sourced
    claim is rated supported / not, with the system hidden behind a row id (the key file is git-ignored);
  * `score` computes failure-path recall from the coded statements, article recall at article level, the supported
    share of claims, and band coverage on events with a published amount.
Synthetic results are never saved or logged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from ..data.schema import UAE_REGULATORS
from . import harness as H
from . import metrics as M
from .splits import DATA_CUT

CONFIG = paths.CONFIG_DIR / "h5_eval.yaml"
REPORT = paths.ROOT / "reports" / "h5_result.json"
SHEETS = paths.ANNOTATION_DIR / "h5"
MODEL = "ScenarioSense"
SYSTEMS = (MODEL, "expert checklist", "single LLM", "LLM + raw retrieval")
NO_SOURCE = {"", "none", "n/a", "na", "null"}


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


# ============================================================================= one record per (event, system)


def _item_id(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _band(lo, hi) -> tuple[float, float] | None:
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and 0 < lo <= hi else None


def normalise(system: str, card, offered: list[str] | None = None, source_text=None, trigger: str = "") -> dict:
    """card: rag.card.ScenarioCard | baselines.checklist.ChecklistCard | baselines.single_llm.BaselineCard (single LLM
    or raw retrieval). LLM baseline claims cite a chunk id ("[P1#0]") or TRIGGER; `offered` = the chunk ids the
    prompt offered (raw retrieval), `source_text(chunk_id) -> str` resolves a chunk to its text for the annotator,
    `trigger` = the trigger text (what a TRIGGER citation points at)."""
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}")
    eid = card.event_id
    rec = {"event_id": eid, "system": system, "fp_items": [], "articles": [], "claims": [], "band": None}
    kind = getattr(card, "kind", "")
    if kind.startswith("scenariosense_card"):
        for f in card.failure_paths:
            rec["fp_items"].append({"item_id": _item_id(eid, system, "fp", f["statement"]), "statement": f["statement"]})
        rec["articles"] = [a["article"] for a in card.articles]
        for it in card.failure_paths + card.control_gaps + card.articles:
            q = it.get("quotes") or {}
            src = "\n".join(f"[{cid}] " + ((trigger if cid == "TRIGGER" else source_text(cid)) + " | quote: "
                                             if source_text else "") + f"\"{qt}\"" for cid, qt in q.items())
            rec["claims"].append({"item_id": _item_id(eid, system, "claim", it["section"], it["statement"]),
                                  "statement": it["statement"], "source": src})
        b = card.severity_band_usd or {}
        rec["band"] = _band(b.get("low", b.get("lo")), b.get("high", b.get("hi")))
    elif kind == "baseline_expert_checklist":
        from ..data.annotation import failure_path_codes

        names = failure_path_codes()
        for c in card.failure_paths:
            st = f"{names.get(c, {}).get('name', c)}"
            rec["fp_items"].append({"item_id": _item_id(eid, system, "fp", c), "statement": st})
        rec["articles"] = list(card.articles)
    else:                                                    # single LLM / raw retrieval BaselineCard
        for s in card.failure_paths:
            rec["fp_items"].append({"item_id": _item_id(eid, system, "fp", s), "statement": s})
        rec["articles"] = list(card.articles)
        for i, c in enumerate(card.claims):
            ref = str(c.get("source", "")).strip()
            cid = ref.strip("[]").strip()
            if cid.upper() == "TRIGGER":
                src = f"[TRIGGER] {trigger}"
            elif cid.lower() in NO_SOURCE:
                src = ref
            elif offered is not None and cid not in offered:
                src = f"[{cid}] (not one of the offered sources - nothing to check it against)"
            else:
                src = f"[{cid}] " + (source_text(cid) if source_text else "")
            rec["claims"].append({"item_id": _item_id(eid, system, "claim", i, c.get("claim", "")),
                                  "statement": str(c.get("claim", "")), "source": src,
                                  "no_source": ref.lower().strip("[]") in NO_SOURCE})
        rec["band"] = _band(card.band_low_usd, card.band_high_usd)
    return rec


# ============================================================================= blinded annotation sheet


def export_sheet(records: list[dict], name: str, triggers: dict[str, str] | None = None, seed: int = 42,
                 out_dir: Path | None = None) -> tuple[Path, Path]:
    """One row per failure-path statement and per sourced claim, shuffled, system hidden. Returns (sheet, key)."""
    rows, key = [], {}
    for r in records:
        for f in r["fp_items"]:
            rows.append({"event_id": r["event_id"], "item_type": "failure_path", "statement": f["statement"],
                         "cited_source": "", "_sys": r["system"], "_item": f["item_id"]})
        for c in r["claims"]:
            if c.get("no_source"):
                continue                                     # unsupported without annotation (config no_source)
            rows.append({"event_id": r["event_id"], "item_type": "claim", "statement": c["statement"],
                         "cited_source": c["source"], "_sys": r["system"], "_item": c["item_id"]})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "row_id", [f"R{i:05d}" for i in range(len(df))])
    for _, r in df.iterrows():
        key[r["row_id"]] = {"system": r["_sys"], "item_id": r["_item"]}
    if triggers:
        df.insert(2, "trigger", df["event_id"].map(triggers).fillna(""))
    df = df.drop(columns=["_sys", "_item"]).assign(fp_code="", supported="", notes="")
    d = out_dir or SHEETS
    d.mkdir(parents=True, exist_ok=True)
    sheet, keyf = d / f"{name}_sheet.csv", d / f"{name}_key.json"
    df.to_csv(sheet, index=False, encoding="utf-8")
    keyf.write_text(json.dumps(key, indent=1), encoding="utf-8")
    return sheet, keyf


def import_sheet(sheet: Path, key: Path) -> pd.DataFrame:
    """Filled sheet + key -> item_id, system, fp_code, supported (validated)."""
    from ..data.annotation import failure_path_codes

    df = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    k = json.loads(Path(key).read_text(encoding="utf-8"))
    codes = set(failure_path_codes()) | {"NONE"}
    bad = []
    for _, r in df.iterrows():
        if r["item_type"] == "failure_path" and r["fp_code"].strip().upper() not in codes:
            bad.append((r["row_id"], "fp_code", r["fp_code"]))
        if r["item_type"] == "claim" and r["supported"].strip().lower() not in ("y", "n"):
            bad.append((r["row_id"], "supported", r["supported"]))
    if bad:
        raise ValueError(f"{len(bad)} unfilled or invalid cells, e.g. {bad[:5]}")
    return pd.DataFrame({"item_id": [k[x]["item_id"] for x in df["row_id"]],
                         "system": [k[x]["system"] for x in df["row_id"]],
                         "fp_code": df["fp_code"].str.strip().str.upper().where(df["item_type"] == "failure_path"),
                         "supported": df["supported"].str.strip().str.lower().eq("y")
                         .where(df["item_type"] == "claim")})


# ============================================================================= scores


def score(events: pd.DataFrame, records: list[dict], ann: pd.DataFrame, systems=SYSTEMS) -> tuple[dict, dict, dict]:
    """-> (per_event[metric][system] aligned with `events`, coverage[system] on events with an amount, counts)."""
    cfg = load_config()["scoring"]
    by = {(r["event_id"], r["system"]): r for r in records}
    a = ann.set_index("item_id")
    per = {m: {s: [] for s in systems} for m in ("completeness", "traceability", "regulatory_fit")}
    counts = {"missing_card": {s: 0 for s in systems}, "no_claims": {s: 0 for s in systems},
              "unannotated_items": 0}
    for _, e in events.iterrows():
        gfp, gart = set(e["gold_failure_paths"]), M.article_ids(e["gold_c1_2026_articles"])
        for s in systems:
            r = by.get((e["event_id"], s))
            if r is None:
                counts["missing_card"][s] += 1
                per["completeness"][s].append(0.0 if gfp else np.nan)
                per["regulatory_fit"][s].append(0.0 if gart else np.nan)
                per["traceability"][s].append(np.nan)
                continue
            coded = set()
            for f in r["fp_items"]:
                if f["item_id"] not in a.index:
                    counts["unannotated_items"] += 1
                    continue
                c = a.at[f["item_id"], "fp_code"]
                if isinstance(c, str) and c != "NONE":
                    coded.add(c)
            rec = M.set_recall(gfp, coded)
            per["completeness"][s].append(np.nan if rec is None else rec)
            rec = M.set_recall(gart, M.article_ids(r["articles"]))
            per["regulatory_fit"][s].append(np.nan if rec is None else rec)
            sup = []
            for c in r["claims"]:
                if c.get("no_source"):
                    sup.append(False)
                elif c["item_id"] in a.index:
                    sup.append(bool(a.at[c["item_id"], "supported"]))
                else:
                    counts["unannotated_items"] += 1
            if not sup:
                counts["no_claims"][s] += 1
            per["traceability"][s].append(M.traceability(sup))
    if "excluded" in cfg["checklist_traceability"]:
        per["traceability"].pop("expert checklist", None)
    cov = {}
    amt = events["amount_usd"] if "amount_usd" in events else pd.Series(np.nan, index=events.index)
    known = events[amt.notna()]
    for s in [x for x in cfg["banded_systems"] if x in systems]:
        hits = []
        for _, e in known.iterrows():
            b = (by.get((e["event_id"], s)) or {}).get("band")
            hits.append(bool(b and b[0] <= e["amount_usd"] <= b[1]))
        cov[s] = hits
    return per, cov, counts


def run(proto: H.Protocol, events: pd.DataFrame, records: list[dict], ann: pd.DataFrame) -> dict:
    """events: UAE gold rows (event_id, regulator, action_date, gold_failure_paths, gold_c1_2026_articles, optional
    amount_usd; is_synthetic). Test set = after the LLM cutoff, on or before the data cut."""
    if not events["regulator"].isin(UAE_REGULATORS).all():
        raise H.ProtocolError("H5 events are UAE gold events only")
    d = pd.to_datetime(events["action_date"], errors="coerce")
    test = events[H.post_cutoff(events, proto.llm_cutoff) & (d <= DATA_CUT)].reset_index(drop=True)
    per, cov, counts = score(test, records, ann)
    if proto.mode == "real" and counts["unannotated_items"]:
        raise H.ProtocolError(f"{counts['unannotated_items']} card items are not annotated: finish the blinded sheet")
    dropped = {}
    for m, v in per.items():                               # a system with nothing scorable cannot be compared
        for s in [s for s, x in v.items() if not np.isfinite(np.asarray(x, float)).any()]:
            dropped.setdefault(m, []).append(s)
            v.pop(s)
    res = H.decide_h5(proto, test, per, MODEL, coverage=cov if cov else None).as_dict()
    res["details"].update({"counts": counts, "systems_not_scorable_by_metric": dropped,
                           "events_before_cutoff_excluded": int(len(events) - len(test))})
    return {"primary": res, "mode": proto.mode, "prereg_sha256": proto.sha256,
            "model_card": load_config()["systems"][MODEL]["card"]}


def save(result: dict) -> Path:
    if result.get("mode") != "real":
        raise H.ProtocolError("synthetic H5 results are never saved as results")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return REPORT


def log(result: dict) -> str:
    p = result["primary"]
    return H.log_result(H.HypothesisResult(**{k: p[k] for k in ("hypothesis", "outcome", "rule", "details", "mode",
                                                                 "prereg_sha256", "prereg_version", "decided_at")}))


def real_events() -> pd.DataFrame:
    """UAE gold rows with the trigger text every system reads (eval.h1.test_frame), their gold sets, source URL and
    published penalty amount (amount_kind 'penalty' only, as DL-2's severity)."""
    from ..data import annotation as A
    from .h1 import test_frame

    t = test_frame()
    g = pd.read_parquet(A.GOLD_PARQUET)[["event_id", "gold_failure_paths", "gold_c1_2026_articles"]]
    ev = pd.read_parquet(paths.EVENTS_PARQUET, columns=["event_id", "source_url", "amount_usd", "amount_kind"])
    ev["amount_usd"] = ev["amount_usd"].where(ev["amount_kind"].eq("penalty"))
    return t.merge(g, on="event_id", how="left").merge(ev[["event_id", "source_url", "amount_usd"]], on="event_id",
                                                        how="left")


def readiness() -> dict:
    from ..data import annotation as A
    from . import prereg

    todo = []
    st = prereg.verify()["status"]
    if st != "approved":
        todo.append(f"pre-registration status is '{st}': the team signs off first")
    if not A.GOLD_PARQUET.exists():
        todo.append("UAE gold labels: finalise them (annotate check / agreement / finalise)")
    todo += load_config()["before_any_real_run"]
    return {"ready": not todo, "waiting_for": todo}


# ============================================================================= simulation


def simulate(n: int = 40, n_amounts: int = 12, seed: int = 0, skill: dict | None = None
             ) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    """Synthetic gold events, normalised records for the four systems and a filled annotation table. `skill[system]`
    = probability that a gold failure path / article is found and a claim is supported. Never evidence."""
    rng = np.random.default_rng(seed)
    skill = skill or {MODEL: 0.85, "expert checklist": 0.5, "single LLM": 0.45, "LLM + raw retrieval": 0.55}
    fps = [f"FP{i:02d}" for i in range(1, 20)]
    arts = ["5", "7", "8", "10", "14", "15"]
    ev = pd.DataFrame({"event_id": [f"SIM-H5-{i}" for i in range(n)], "regulator": rng.choice(["CBUAE", "DFSA"], n),
                       "action_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D"),
                       "gold_failure_paths": [list(rng.choice(fps, rng.integers(1, 4), replace=False)) for _ in range(n)],
                       "gold_c1_2026_articles": [list(rng.choice(arts, rng.integers(1, 3), replace=False))
                                                 for _ in range(n)],
                       "amount_usd": np.where(np.arange(n) < n_amounts, rng.lognormal(13, 1, n), np.nan),
                       "is_synthetic": True})
    recs, ann = [], []
    for _, e in ev.iterrows():
        for s, p in skill.items():
            fp_items = []
            for g in e["gold_failure_paths"]:
                iid = _item_id(e["event_id"], s, "fp", g)
                fp_items.append({"item_id": iid, "statement": f"statement {g}"})
                ann.append({"item_id": iid, "system": s, "fp_code": g if rng.uniform() < p else "NONE",
                            "supported": None})
            arts_p = [a for a in e["gold_c1_2026_articles"] if rng.uniform() < p]
            claims = []
            if s != "expert checklist":
                for j in range(3):
                    iid = _item_id(e["event_id"], s, "claim", j)
                    claims.append({"item_id": iid, "statement": f"claim {j}", "source": "[S1]"})
                    ann.append({"item_id": iid, "system": s, "fp_code": None, "supported": bool(rng.uniform() < p)})
            band = None
            if s != "expert checklist" and np.isfinite(e["amount_usd"]):
                w = 2.5 if s == MODEL else 1.3
                c = e["amount_usd"] * rng.lognormal(0, 0.5)
                band = (c / w, c * w)
            recs.append({"event_id": e["event_id"], "system": s, "fp_items": fp_items, "articles": arts_p,
                         "claims": claims, "band": band})
    return ev, recs, pd.DataFrame(ann)
