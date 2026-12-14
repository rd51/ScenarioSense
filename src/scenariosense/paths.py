"""Canonical filesystem locations. Everything is resolved from the prototype/ root."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SECRETS_DIR = ROOT / "secrets"
ENV_FILE = SECRETS_DIR / ".env"   # READ-ONLY for all code and tests: only the user edits it
ENV_EXAMPLE = ROOT / ".env.example"

CONFIG_DIR = ROOT / "config"
JURISDICTIONS_DIR = CONFIG_DIR / "jurisdictions"
PREREG_DIR = ROOT / "prereg"
PROMPTS_DIR = ROOT / "prompts"
LOGS_DIR = ROOT / "logs"

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
PCOLD_DIR = EXTERNAL_DIR / "pcold"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
ANNOTATION_DIR = DATA_DIR / "annotation"

EVENTS_PARQUET = PROCESSED_DIR / "events.parquet"
PCOLD_PARQUET = PROCESSED_DIR / "pcold_train.parquet"
FDIC_FAILURES_PARQUET = PROCESSED_DIR / "context_fdic_failures.parquet"
BUILD_MANIFEST = PROCESSED_DIR / "build_manifest.json"
RAW_MANIFEST = RAW_DIR / "MANIFEST.json"
DATA_CARD = DATA_DIR / "data_card.md"
UAE_GOLD_QUEUE = ANNOTATION_DIR / "uae_gold_queue.csv"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, PCOLD_DIR, SYNTHETIC_DIR, ANNOTATION_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
