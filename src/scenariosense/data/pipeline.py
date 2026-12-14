"""Phase-1 pipeline: import -> (collect) -> build events -> P-COLD -> annotation queue -> data card -> MLflow."""

from __future__ import annotations

import json

import pandas as pd

from .. import paths
from ..logging_utils import get_logger
from ..repro import mlflow_setup, seed_everything, sha256_file
from .schema import UAE_REGULATORS

log = get_logger("data.pipeline")

QUEUE_COLUMNS = [
    "event_id", "regulator", "action_date", "entity", "action_type", "description", "source_url",
    "source_url_kind",
    # the regulator's own decision text (plain-text file, repo-relative; OCR'd scans say so in the file header)
    "document_text_file",
    # annotator 1 / annotator 2 work independently; weak labels are deliberately NOT shown (anchoring)
    "a1_basel_L1", "a1_failure_paths", "a1_c1_2026_articles", "a1_document_read", "a1_notes",
    "a2_basel_L1", "a2_failure_paths", "a2_c1_2026_articles", "a2_document_read", "a2_notes",
    "adjudicated_basel_L1", "adjudicated_failure_paths", "adjudicated_c1_2026_articles", "adjudicator",
]


ANNOTATION_COLUMNS = [c for c in QUEUE_COLUMNS if c.startswith(("a1_", "a2_", "adjudicat"))]
REFERENCE_COLUMNS = [c for c in QUEUE_COLUMNS if c not in ANNOTATION_COLUMNS and c != "event_id"]


def _text_files() -> dict[str, str]:
    """source_url -> document text file, from the documents table (empty if the pass has not run)."""
    from .documents import OUT

    if not OUT.exists():
        return {}
    d = pd.read_parquet(OUT, columns=["source_url", "text_file", "n_chars"])
    d = d[d.text_file.notna() & (d.n_chars >= 500)].drop_duplicates("source_url")
    return dict(zip(d.source_url, d.text_file))


def write_annotation_queue(ev: pd.DataFrame) -> dict:
    """Create/extend the UAE gold queue.

    Annotation columns (a1_*, a2_*, adjudicat*) are NEVER written for an existing row. Reference columns (what the
    annotator reads: description, source_url, document_text_file, ...) are refreshed from the current event table,
    so a better source reaches rows already in the queue. New events are appended. Weak labels are never shown.
    """
    uae = ev[ev["regulator"].isin(UAE_REGULATORS) & ev["is_enforcement"].fillna(False).astype(bool)].copy()
    uae["action_date"] = pd.to_datetime(uae["action_date"]).dt.date
    uae["document_text_file"] = uae["source_url"].map(_text_files())
    for c in QUEUE_COLUMNS:
        if c not in uae.columns:
            uae[c] = ""
    uae = uae[QUEUE_COLUMNS].astype(str).replace({"None": "", "nan": "", "NaT": ""})
    paths.ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    if not paths.UAE_GOLD_QUEUE.exists():
        uae.to_csv(paths.UAE_GOLD_QUEUE, index=False, encoding="utf-8")
        return {"existing": 0, "appended": len(uae), "refreshed": 0}
    old = pd.read_csv(paths.UAE_GOLD_QUEUE, dtype=str, keep_default_na=False)
    for c in QUEUE_COLUMNS:
        if c not in old.columns:
            old[c] = ""
    extra = [c for c in old.columns if c not in QUEUE_COLUMNS]          # keep any column a team member added
    ref = uae.set_index("event_id")[REFERENCE_COLUMNS]
    hit = old["event_id"].isin(ref.index)
    before = old.loc[hit, REFERENCE_COLUMNS].copy()
    old.loc[hit, REFERENCE_COLUMNS] = ref.loc[old.loc[hit, "event_id"]].to_numpy()
    refreshed = int((old.loc[hit, REFERENCE_COLUMNS] != before).any(axis=1).sum())
    new = uae[~uae["event_id"].isin(set(old["event_id"]))]
    out = pd.concat([old[QUEUE_COLUMNS + extra], new], ignore_index=True)
    out.to_csv(paths.UAE_GOLD_QUEUE, index=False, encoding="utf-8")
    return {"existing": len(old), "appended": len(new), "refreshed": refreshed,
            "orphaned(no longer in events)": int((~hit).sum())}


def run_phase1(collect: bool = False) -> dict:
    from .collectors import run_collectors
    from .data_card import write_data_card
    from .normalise import build
    from .pcold import build_pcold
    from .raw_import import import_hand_scraped, import_pcold

    seed = seed_everything()
    paths.ensure_dirs()
    out: dict = {"seed": seed}
    out["import"] = {"raw": import_hand_scraped(), "pcold": import_pcold()}
    if collect:
        out["collect"] = run_collectors(["fed", "occ", "fdic", "cfpb"])
    ev, manifest = build()
    pc = build_pcold()
    out["annotation_queue"] = write_annotation_queue(ev)
    card = write_data_card()
    out["events"] = manifest["rows_by_regulator"]
    out["pcold_rows"] = len(pc)
    out["data_card"] = card

    mlflow = mlflow_setup("scenariosense-data")
    with mlflow.start_run(run_name="phase1-data-build") as run:
        mlflow.set_tags({"ss.stage": "data", "ss.phase": "1", "build_version": manifest["build_version"],
                         "weak_label_version": manifest["weak_label_version"]})
        mlflow.log_params({"seed": seed, "aed_per_usd": manifest["aed_per_usd"],
                           "events_sha256": manifest.get("events_sha256", ""),
                           **{f"input.{k}.sha256": v.get("sha256", "absent")[:16] for k, v in manifest["inputs"].items()}})
        mlflow.log_metrics({f"rows.{k}": v for k, v in manifest["rows_by_regulator"].items()})
        mlflow.log_metric("rows.total", manifest["rows"])
        mlflow.log_metric("pcold.rows", len(pc))
        for f in (paths.DATA_CARD, paths.BUILD_MANIFEST, paths.RAW_MANIFEST, paths.PREREG_DIR / "LOCK.json"):
            if f.exists():
                mlflow.log_artifact(str(f))
        out["mlflow_run_id"] = run.info.run_id
    out["prereg_lock"] = json.loads((paths.PREREG_DIR / "LOCK.json").read_text()) if (
        paths.PREREG_DIR / "LOCK.json").exists() else None
    out["events_sha256"] = sha256_file(paths.EVENTS_PARQUET)
    return out
