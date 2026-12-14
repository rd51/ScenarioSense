"""Load P-COLD (Zhu, Chang & Li 2024) as the DL-1 cross-lingual training backbone.

    data/external/pcold/train.xlsx  ->  data/processed/pcold_train.parquet

P-COLD labels are the authors' gold labels (Basel L1 loss type, causal factor, business line), in Chinese.
They are mapped to Basel codes with fixed tables (basel.py); any unmapped value stops the load - nothing
is guessed. A seeded, stratified train/validation split is attached for model selection only; the H1 TEST
set is the gold-annotated UAE events (pre-registration), never P-COLD.
"""

from __future__ import annotations

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from .. import paths
from ..config import get_settings
from ..logging_utils import get_logger
from ..repro import sha256_file
from .basel import PCOLD_BUSINESS_TO_EN, PCOLD_CAUSE_TO_EN, PCOLD_LOSSTYPE_TO_BASEL

log = get_logger("data.pcold")

PCOLD_REPO = "https://github.com/cy21peng/oprisk"
VAL_FRACTION = 0.15


class PcoldMappingError(ValueError):
    pass


def _map(series: pd.Series, table: dict[str, str], field: str) -> pd.Series:
    s = series.astype(str).str.strip()
    unmapped = sorted(set(s) - set(table))
    if unmapped:
        raise PcoldMappingError(f"P-COLD {field}: unmapped values {unmapped} - extend basel.py, do not guess")
    return s.map(table)


def build_pcold(write: bool = True) -> pd.DataFrame:
    f = paths.PCOLD_DIR / "train.xlsx"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run `python -m scenariosense import-raw`")
    raw = pd.read_excel(f, dtype=str)
    need = {"num", "title", "news", "reason", "losstype", "business"}
    if not need <= set(raw.columns):
        raise PcoldMappingError(f"train.xlsx columns changed: {list(raw.columns)}")
    sha = sha256_file(f)
    df = pd.DataFrame({
        "pcold_id": raw["num"].astype(str).str.strip(),
        "title": raw["title"].astype(str).str.strip(),
        "text": raw["news"].astype(str).str.strip(),
        "language": "zh",
        "basel_L1_label": _map(raw["losstype"], PCOLD_LOSSTYPE_TO_BASEL, "losstype"),
        "basel_L1_label_source": "pcold_gold(Zhu,Chang&Li_2024)",
        "cause": _map(raw["reason"], PCOLD_CAUSE_TO_EN, "reason"),
        "business_line": _map(raw["business"], PCOLD_BUSINESS_TO_EN, "business"),
        "losstype_zh": raw["losstype"].astype(str).str.strip(),
        "source_url": PCOLD_REPO + "/blob/main/train.xlsx",
        "source_row": raw["num"].astype(str).str.strip(),
        "source_sha256": sha,
    })
    # exact duplicate news texts would leak between train and validation - group them
    df["text_hash"] = df["text"].map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()[:16])
    dup = df["text_hash"].duplicated(keep=False)
    df["duplicate_text"] = dup
    # seeded, stratified split at the level of unique texts (duplicates share a split)
    seed = get_settings().RANDOM_SEED
    uniq = df.drop_duplicates("text_hash")[["text_hash", "basel_L1_label"]]
    counts = uniq["basel_L1_label"].value_counts()
    strat = uniq["basel_L1_label"].where(uniq["basel_L1_label"].map(counts) >= 2, "RARE")
    tr, va = train_test_split(uniq["text_hash"], test_size=VAL_FRACTION, random_state=seed, stratify=strat)
    df["split"] = df["text_hash"].map({**{h: "train" for h in tr}, **{h: "val" for h in va}})
    if write:
        paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(paths.PCOLD_PARQUET, index=False)
        log.info("P-COLD: %d rows (%d duplicate texts) -> %s", len(df), int(dup.sum()), paths.PCOLD_PARQUET)
    return df


def load_pcold() -> pd.DataFrame:
    if not paths.PCOLD_PARQUET.exists():
        raise FileNotFoundError("pcold_train.parquet missing - run `python -m scenariosense load-pcold`")
    return pd.read_parquet(paths.PCOLD_PARQUET)
