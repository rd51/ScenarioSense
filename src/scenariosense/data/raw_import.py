"""Bring the hand-scraped files and the P-COLD clone into prototype/data/ - by COPY, never move.

    ../scrapped data/ssense_*.csv   ->  data/raw/<canonical>.csv      (+ data/raw/MANIFEST.json)
    ../data/external/pcold/*        ->  data/external/pcold/*         (+ PROVENANCE.md)

Raw files are treated as immutable evidence: an existing raw file with different content is never
overwritten silently (pass force=True to replace it; the manifest keeps both hashes).
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import pandas as pd

from .. import paths
from ..config import get_settings
from ..logging_utils import get_logger
from ..repro import sha256_file

log = get_logger("data.raw_import")

# canonical name -> accepted source stems (first match wins). Scrape date/method from data_pipeline/README.md.
HAND_SCRAPED: dict[str, list[str]] = {
    "cbuae_enforcement": ["ssense_cbuae_enforcement"],
    "dfsa_regulatory_actions": ["ssense_dfsa_regulatory_actions (1)", "ssense_dfsa_regulatory_actions"],
    "vara_enforcement": ["ssense_vara_enforcement"],
    "fincen_enforcement": ["ssense_fincen_enforcement"],
    # Listed in data/data_inventory.csv as scraped on 26 Nov but NOT present on disk as of 9 Dec 2026:
    "fed_enforcement_actions": ["ssense_fed_enforcement_actions"],
    "sec_litigation_releases": ["ssense_sec_litigation_releases"],
    "streamB_news_mena": ["ssense_streamB_news_mena"],
}
SCRAPED_ON = "2026-11-26"
SCRAPE_METHOD = "manual scrape via Chrome (team, Data Sprint 1)"


def load_manifest() -> dict:
    if paths.RAW_MANIFEST.exists():
        return json.loads(paths.RAW_MANIFEST.read_text(encoding="utf-8"))
    return {"files": {}}


def save_manifest(m: dict) -> None:
    paths.RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths.RAW_MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def register_raw(name: str, file: Path, origin: str, method: str, collected_on: str, note: str = "") -> dict:
    """Record a raw file (from import or a collector) in data/raw/MANIFEST.json."""
    m = load_manifest()
    try:
        rows = int(len(pd.read_csv(file)))
    except Exception:  # non-CSV or unreadable - still register the bytes
        rows = None
    entry = {
        "file": file.name,
        "origin": origin,
        "method": method,
        "collected_on": collected_on,
        "registered_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256_file(file),
        "bytes": file.stat().st_size,
        "rows": rows,
        "note": note,
    }
    prev = m["files"].get(name)
    if prev and prev.get("sha256") != entry["sha256"]:
        entry["previous_sha256"] = prev.get("sha256")
    m["files"][name] = entry
    save_manifest(m)
    return entry


def import_hand_scraped(force: bool = False) -> dict[str, str]:
    """Copy the team's scraped CSVs into data/raw. Returns {canonical: status}."""
    s = get_settings()
    src_dir = s.resolve(s.RAW_SOURCE_DIR)
    paths.RAW_DIR.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    for canonical, stems in HAND_SCRAPED.items():
        src = next(
            (src_dir / f"{st}.csv" for st in stems
             if (src_dir / f"{st}.csv").exists() and (src_dir / f"{st}.csv").stat().st_size > 200),
            None,
        )
        if src is None:
            if (paths.RAW_DIR / f"{canonical}.csv").exists():
                status[canonical] = "not in source folder; data/raw has a collector copy (kept)"
                continue
            status[canonical] = "MISSING at source (empty or absent)"
            log.warning("raw import: %s not found in %s (tried %s)", canonical, src_dir, stems)
            continue
        dest = paths.RAW_DIR / f"{canonical}.csv"
        if dest.exists() and sha256_file(dest) == sha256_file(src):
            status[canonical] = "unchanged"
        elif dest.exists() and not force:
            status[canonical] = "KEPT existing (differs from source; use force=True to replace)"
            log.warning("raw import: %s differs from %s - kept existing", dest.name, src)
            continue
        else:
            shutil.copy2(src, dest)
            status[canonical] = "copied"
        register_raw(canonical, dest, origin=str(src), method=SCRAPE_METHOD, collected_on=SCRAPED_ON)
    return status


PCOLD_PROVENANCE = """# P-COLD - provenance

Copied (not moved) from `{src}` on {today} by `scenariosense import-raw`.

* Dataset: Public Chinese Operational Loss Database (P-COLD), Zhu, Chang & Li (2024), Scientific Data.
* Repository: https://github.com/cy21peng/oprisk (cloned by the team 26 Nov 2026).
* What is here: the authors' extraction code and `train.xlsx` = **1,299 labelled Chinese news items**
  (fields: num, title, news, reason, losstype, business). The full 3,723-event database with loss amounts
  is NOT in this folder (it is distributed via Scientific Data / figshare).
* Role in ScenarioSense: cross-lingual training backbone for DL-1 only (CLAUDE.md §4, §7).
* Data files are git-ignored; re-create this folder with `python -m scenariosense import-raw`.

SHA-256 of train.xlsx at import: `{sha}`
"""


def import_pcold(force: bool = False) -> dict[str, str]:
    s = get_settings()
    src_dir = s.resolve(s.PCOLD_SOURCE_DIR)
    paths.PCOLD_DIR.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    if not (src_dir / "train.xlsx").exists():
        log.error("P-COLD train.xlsx not found in %s", src_dir)
        return {"train.xlsx": "MISSING at source"}
    for f in sorted(p for p in src_dir.iterdir() if p.is_file()):
        dest = paths.PCOLD_DIR / f.name
        if dest.exists() and sha256_file(dest) == sha256_file(f):
            status[f.name] = "unchanged"
            continue
        if dest.exists() and not force:
            status[f.name] = "KEPT existing (differs)"
            continue
        shutil.copy2(f, dest)
        status[f.name] = "copied"
    (paths.PCOLD_DIR / "PROVENANCE.md").write_text(
        PCOLD_PROVENANCE.format(src=src_dir, today=dt.date.today().isoformat(),
                                sha=sha256_file(paths.PCOLD_DIR / "train.xlsx")),
        encoding="utf-8",
    )
    return status
