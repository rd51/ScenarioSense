"""Gold-annotation workflow (prereg global.gold_labels): two independent annotators, Cohen's kappa per field,
adjudication by a third member, adjudicated label = gold.

    python -m scenariosense annotate export --annotator a1   -> data/annotation/sheets/uae_a1.csv (own columns only)
    python -m scenariosense annotate import --annotator a1 <sheet.csv>
    python -m scenariosense annotate check                    -> invalid codes / articles, progress
    python -m scenariosense annotate agreement                -> kappa per field + adjudication_needed.csv
    python -m scenariosense annotate finalise                 -> data/annotation/uae_gold.parquet

Independence: each annotator works on an exported sheet that holds only the reference columns and their own
columns - not the other annotator's labels, not the weak labels. Import writes back only that annotator's columns.
Nothing here ever fills a label: where the two annotators agree, `finalise` takes the agreed value; everything
else needs an adjudicator's entry.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import paths
from .basel import BASEL_L1
from .pipeline import QUEUE_COLUMNS, REFERENCE_COLUMNS

FIELDS = ("basel_L1", "failure_paths", "c1_2026_articles")
MULTI = ("failure_paths", "c1_2026_articles")
ANNOTATORS = ("a1", "a2")
FAILURE_PATHS_YAML = paths.CONFIG_DIR / "annotation" / "failure_paths_v1.yaml"
SHEETS_DIR = paths.ANNOTATION_DIR / "sheets"
ADJUDICATION_CSV = paths.ANNOTATION_DIR / "adjudication_needed.csv"
GOLD_PARQUET = paths.ANNOTATION_DIR / "uae_gold.parquet"
US_DEV_QUEUE = paths.ANNOTATION_DIR / "us_dev_queue.csv"
US_DEV_REGULATORS = ("OCC", "FRB", "SEC", "CFPB", "FinCEN")      # prereg v1.5: 60 each, seed 42
US_DEV_PER_REGULATOR = 60
DOC_READ = {"yes", "partial", "no"}


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(paths.ROOT))
    except ValueError:
        return str(p)


def failure_path_codes() -> dict[str, dict]:
    return yaml.safe_load(FAILURE_PATHS_YAML.read_text(encoding="utf-8"))["codes"]


def article_ok(a: str) -> bool:
    from ..gcc.profile import load_profile

    # article level ("7") or a clause under it ("7.13"); scoring compares at article level (eval.metrics.article_ids)
    if not re.fullmatch(r"\d+(\.\d+)*", a):
        return False
    art = load_profile("UAE").regulatory.article_index.get(a)
    return art is not None and art.mappable


def split_set(v) -> list[str]:
    """'FP02; FP03' -> ['FP02', 'FP03'] (';' or ',' separated, blanks dropped, order kept, no repeats)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    out = []
    for x in str(v).replace(",", ";").split(";"):
        x = x.strip().upper() if x.strip().upper().startswith("FP") else x.strip()
        if x and x not in out:
            out.append(x)
    return out


def load_queue(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(path or paths.UAE_GOLD_QUEUE, dtype=str, keep_default_na=False)


# ----------------------------------------------------------------------------- US dev queue


def build_us_dev_queue(events: pd.DataFrame | None = None, out: Path | None = None) -> dict:
    """prereg global.gold_labels.us_dev: 60 enforcement events per US regulator, simple random within regulator,
    numpy default_rng(42) over event ids sorted, so the draw is reproducible. Written once; never overwritten."""
    out = out or US_DEV_QUEUE
    if out.exists():
        raise FileExistsError(f"{out} exists - the US dev sample is drawn once; delete it only by team decision")
    ev = pd.read_parquet(paths.EVENTS_PARQUET) if events is None else events
    ev = ev[ev["is_enforcement"].fillna(False).astype(bool)]
    rng = np.random.default_rng(42)
    parts = []
    for reg in US_DEV_REGULATORS:
        ids = np.sort(ev.loc[ev["regulator"] == reg, "event_id"].astype(str).unique())
        if len(ids) < US_DEV_PER_REGULATOR:
            raise ValueError(f"{reg} has {len(ids)} enforcement events, fewer than {US_DEV_PER_REGULATOR}")
        pick = set(rng.choice(ids, size=US_DEV_PER_REGULATOR, replace=False))
        parts.append(ev[(ev["regulator"] == reg) & ev["event_id"].astype(str).isin(pick)])
    q = pd.concat(parts, ignore_index=True)
    for c in QUEUE_COLUMNS:
        if c not in q.columns:
            q[c] = ""
    q = q[QUEUE_COLUMNS].astype(str).replace({"None": "", "nan": "", "NaT": "", "<NA>": ""})
    out.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(out, index=False, encoding="utf-8")
    return {"file": _rel(out), "rows": len(q), "by_regulator": q["regulator"].value_counts().to_dict()}


# ----------------------------------------------------------------------------- sheets


def export_sheet(annotator: str, queue: Path | None = None, out_dir: Path | None = None) -> Path:
    if annotator not in ANNOTATORS:
        raise ValueError(f"annotator must be one of {ANNOTATORS} (the adjudicator works on adjudication_needed.csv)")
    q = load_queue(queue)
    own = [c for c in QUEUE_COLUMNS if c.startswith(annotator + "_")]
    stem = "us_dev" if queue is not None and Path(queue).name.startswith("us_dev") else "uae"
    out = (out_dir or SHEETS_DIR) / f"{stem}_{annotator}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"{out} exists - import it first or move it away; an export never overwrites work")
    q[["event_id"] + REFERENCE_COLUMNS + own].to_csv(out, index=False, encoding="utf-8-sig")
    return out


def import_sheet(annotator: str, sheet: Path, queue: Path | None = None) -> dict:
    """Write the annotator's own columns back into the queue. Refuses unknown events or foreign columns."""
    qpath = queue or paths.UAE_GOLD_QUEUE
    q = load_queue(qpath)
    s = pd.read_csv(sheet, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    own = [c for c in QUEUE_COLUMNS if c.startswith(annotator + "_")]
    other = [c for c in s.columns if c.startswith(("a1_", "a2_", "adjudicat")) and c not in own]
    if other:
        raise ValueError(f"sheet holds columns that are not {annotator}'s: {other}")
    unknown = set(s["event_id"]) - set(q["event_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} event id(s) not in the queue, e.g. {sorted(unknown)[:3]}")
    idx = q.set_index("event_id")
    before = idx.loc[s["event_id"], own].copy()
    idx.loc[s["event_id"], own] = s.set_index("event_id")[own].to_numpy()
    changed = int((idx.loc[s["event_id"], own] != before).any(axis=1).sum())
    idx.reset_index()[q.columns].to_csv(qpath, index=False, encoding="utf-8")
    return {"annotator": annotator, "rows_in_sheet": len(s), "rows_changed": changed}


# ----------------------------------------------------------------------------- validation


def check(q: pd.DataFrame | None = None) -> dict:
    """Invalid entries per column, and progress. Empty cells are 'not yet done', never errors."""
    q = load_queue() if q is None else q
    fps = set(failure_path_codes())
    problems: list[dict] = []
    for who in ANNOTATORS + ("adjudicated",):
        for _, r in q.iterrows():
            l1 = r.get(f"{who}_basel_L1", "").strip()
            if l1 and l1 not in BASEL_L1:
                problems.append({"event_id": r["event_id"], "column": f"{who}_basel_L1", "value": l1})
            for v in split_set(r.get(f"{who}_failure_paths", "")):
                if v not in fps:
                    problems.append({"event_id": r["event_id"], "column": f"{who}_failure_paths", "value": v})
            for v in split_set(r.get(f"{who}_c1_2026_articles", "")):
                if not article_ok(v):
                    problems.append({"event_id": r["event_id"], "column": f"{who}_c1_2026_articles", "value": v})
            dr = r.get(f"{who}_document_read", "").strip().lower()
            if who != "adjudicated" and dr and dr not in DOC_READ:
                problems.append({"event_id": r["event_id"], "column": f"{who}_document_read", "value": dr})
    done = {who: int((q[f"{who}_basel_L1"].str.strip() != "").sum()) for who in ANNOTATORS + ("adjudicated",)}
    return {"rows": len(q), "labelled": done, "problems": problems}


# ----------------------------------------------------------------------------- agreement


def cohen_kappa(a: Iterable, b: Iterable) -> float:
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    po = np.mean([x == y for x, y in zip(a, b)])
    pa = np.array([a.count(c) for c in cats]) / len(a)
    pb = np.array([b.count(c) for c in cats]) / len(b)
    pe = float(pa @ pb)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def _jaccard(x: set, y: set) -> float:
    return 1.0 if not x and not y else len(x & y) / len(x | y)


def agreement(q: pd.DataFrame | None = None, write: bool = True) -> dict:
    """Kappa on Basel L1; for the two set fields, mean Jaccard and the mean of per-code binary kappas (codes used
    by either annotator). Only rows both annotators finished count. Writes the disagreements for adjudication."""
    q = load_queue() if q is None else q
    both = q[(q["a1_basel_L1"].str.strip() != "") & (q["a2_basel_L1"].str.strip() != "")]
    out: dict = {"rows_both_done": len(both)}
    out["basel_L1"] = {"kappa": cohen_kappa(both["a1_basel_L1"], both["a2_basel_L1"]),
                       "raw_agreement": float((both["a1_basel_L1"] == both["a2_basel_L1"]).mean()) if len(both) else None}
    dis = []
    for f in MULTI:
        s1 = [set(split_set(v)) for v in both[f"a1_{f}"]]
        s2 = [set(split_set(v)) for v in both[f"a2_{f}"]]
        codes = sorted(set().union(*s1, *s2)) if s1 else []
        per = {c: cohen_kappa([c in x for x in s1], [c in y for y in s2]) for c in codes}
        vals = [v for v in per.values() if not np.isnan(v)]
        out[f] = {"mean_jaccard": float(np.mean([_jaccard(x, y) for x, y in zip(s1, s2)])) if s1 else None,
                  "mean_per_code_kappa": float(np.mean(vals)) if vals else None, "per_code_kappa": per}
    for _, r in both.iterrows():
        diff = [f for f in FIELDS if (r[f"a1_{f}"].strip() if f == "basel_L1" else set(split_set(r[f"a1_{f}"])))
                != (r[f"a2_{f}"].strip() if f == "basel_L1" else set(split_set(r[f"a2_{f}"])))]
        if diff:
            dis.append({"event_id": r["event_id"], "fields_in_dispute": ";".join(diff),
                        **{f"a1_{f}": r[f"a1_{f}"] for f in FIELDS}, **{f"a2_{f}": r[f"a2_{f}"] for f in FIELDS},
                        "a1_notes": r["a1_notes"], "a2_notes": r["a2_notes"],
                        "document_text_file": r["document_text_file"], "source_url": r["source_url"]})
    out["disagreements"] = len(dis)
    if write:
        ADJUDICATION_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dis).to_csv(ADJUDICATION_CSV, index=False, encoding="utf-8-sig")
        out["adjudication_file"] = _rel(ADJUDICATION_CSV)
    return out


# ----------------------------------------------------------------------------- gold


def finalise(q: pd.DataFrame | None = None, write: bool = True) -> dict:
    """Gold = adjudicated value where an adjudicator entered one, else the value both annotators agree on.
    Rows where the annotators disagree and no adjudicator has ruled stay out of the gold set (reported)."""
    q = load_queue() if q is None else q
    if check(q)["problems"]:
        raise ValueError("the queue has invalid entries - run `annotate check` and fix them first")
    rows, pending = [], []
    for _, r in q.iterrows():
        if not (r["a1_basel_L1"].strip() and r["a2_basel_L1"].strip()):
            continue
        g, how = {}, {}
        for f in FIELDS:
            adj = r[f"adjudicated_{f}"].strip()
            if f == "basel_L1":
                a1, a2 = r["a1_basel_L1"].strip(), r["a2_basel_L1"].strip()
                agreed = a1 if a1 == a2 else None
            else:
                a1, a2 = set(split_set(r[f"a1_{f}"])), set(split_set(r[f"a2_{f}"]))
                agreed = sorted(a1) if a1 == a2 else None
            if adj:
                g[f], how[f] = (adj if f == "basel_L1" else split_set(adj)), "adjudicated"
            elif agreed is not None:
                g[f], how[f] = agreed, "agreed"
            else:
                g = None
                break
        if g is None:
            pending.append(r["event_id"])
            continue
        rows.append({"event_id": r["event_id"], "regulator": r["regulator"], "action_date": r["action_date"],
                     "gold_basel_L1": g["basel_L1"], "gold_failure_paths": g["failure_paths"],
                     "gold_c1_2026_articles": g["c1_2026_articles"],
                     "gold_source": ";".join(f"{f}={how[f]}" for f in FIELDS),
                     "adjudicator": r["adjudicator"], "labels_source": "gold_two_annotator_v1"})
    gold = pd.DataFrame(rows)
    if write and len(gold):
        gold.to_parquet(GOLD_PARQUET, index=False)
    return {"gold_rows": len(gold), "awaiting_adjudication": len(pending), "pending_ids": pending[:20],
            "file": _rel(GOLD_PARQUET) if write and len(gold) else None}
