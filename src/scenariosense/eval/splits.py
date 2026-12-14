"""Leakage-free evaluation splits (pre-registration `global.splits`, `leakage_guards`).

- Rolling-origin, annual origins: train on events dated < origin, test on [origin, origin + 1 year).
- Group-by-institution: events of any institution present in a test fold are removed from that fold's training data.
- Anonymised parties cannot be grouped: their leakage is unverifiable, so it is counted and reported, never hidden.
- Date precision: a month-precision event counts as on/after a boundary only if its WHOLE month is on/after it, and
  as before a boundary only if its whole month is before it (stored as the 1st of the month).
- Data cut: events after `protocol.data_cut` are live-demo (Kind 3) only and never enter a fold.
- RAG guard: `retrieval_corpus_mask` gives, for one evaluated event, only events strictly before it (never itself).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATA_CUT = pd.Timestamp("2026-11-26")      # preregistration.yaml protocol.data_cut (checked in tests/test_eval_*)

_SUFFIX = re.compile(r"\b(limited|ltd|llc|llp|plc|pjsc|psc|inc|incorporated|corp|corporation|co|company|n\.?a|"
                     r"s\.?a|ag|bhd|sdn|the|branch|difc|dubai|uae|representative|office)\b")


def institution_key(name: object) -> str:
    """Normalised institution name for grouping ('Mirabaud (Middle East) Limited' ~ 'Mirabaud (Middle East) Ltd')."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    s = _SUFFIX.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _bounds(df: pd.DataFrame, date_col: str, precision_col: str | None) -> tuple[pd.Series, pd.Series]:
    """(earliest, latest) instant each event could have happened, from its date precision."""
    d = pd.to_datetime(df[date_col])
    if precision_col is None or precision_col not in df:
        return d, d
    month = df[precision_col].eq("month").to_numpy()
    start = d.where(~month, d.dt.to_period("M").dt.start_time)
    end = d.where(~month, d.dt.to_period("M").dt.end_time.dt.normalize())
    return start, end


def on_or_after(df: pd.DataFrame, t: pd.Timestamp, date_col: str = "action_date",
                precision_col: str | None = "date_precision") -> pd.Series:
    start, _ = _bounds(df, date_col, precision_col)
    return start >= t


def strictly_before(df: pd.DataFrame, t: pd.Timestamp, date_col: str = "action_date",
                    precision_col: str | None = "date_precision") -> pd.Series:
    _, end = _bounds(df, date_col, precision_col)
    return end < t


def post_cutoff(df: pd.DataFrame, cutoff: str | pd.Timestamp, date_col: str = "action_date",
                precision_col: str | None = "date_precision") -> pd.Series:
    """Strictly after the LLM training cutoff, at the event's own precision (the whole month must be after it)."""
    return on_or_after(df, pd.Timestamp(cutoff) + pd.Timedelta(days=1), date_col, precision_col)


@dataclass
class Fold:
    origin: pd.Timestamp
    train: np.ndarray                        # row positions
    test: np.ndarray
    removed_by_grouping: int                 # training events dropped because their institution is in the test fold
    anonymised_in_test: int                  # test events whose party cannot be grouped (leakage unverifiable)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"origin": str(self.origin.date()), "n_train": int(len(self.train)), "n_test": int(len(self.test)),
                "removed_by_grouping": self.removed_by_grouping, "anonymised_in_test": self.anonymised_in_test,
                "notes": self.notes}


def rolling_origin_folds(df: pd.DataFrame, origins: list[int] | None = None, *, date_col: str = "action_date",
                         precision_col: str | None = "date_precision", group_col: str | None = "entity",
                         named_col: str | None = "entity_is_named", data_cut: pd.Timestamp = DATA_CUT,
                         min_test: int = 1) -> list[Fold]:
    """Annual rolling-origin folds with group-by-institution. `origins` are years (default: every year with data)."""
    df = df.reset_index(drop=True)
    in_cut = strictly_before(df, data_cut + pd.Timedelta(days=1), date_col, precision_col).to_numpy()
    years = pd.to_datetime(df[date_col]).dt.year
    if origins is None:
        origins = sorted(set(years[in_cut]))[1:]          # the first year has nothing before it to train on
    keys = df[group_col].map(institution_key) if group_col else None
    named = (df[named_col].fillna(True).astype(bool).to_numpy() if named_col and named_col in df
             else np.ones(len(df), bool))
    folds = []
    for y in origins:
        o, e = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        test = in_cut & on_or_after(df, o, date_col, precision_col).to_numpy() & \
            strictly_before(df, e, date_col, precision_col).to_numpy()
        train = in_cut & strictly_before(df, o, date_col, precision_col).to_numpy()
        removed = 0
        if keys is not None:
            test_keys = set(keys[test & named]) - {""}
            clash = train & named & keys.isin(test_keys).to_numpy()
            removed = int(clash.sum())
            train &= ~clash
        if test.sum() < min_test or train.sum() == 0:
            continue
        f = Fold(o, np.flatnonzero(train), np.flatnonzero(test), removed, int((test & ~named).sum()))
        straddle = in_cut & ~test & ~train & (years == y).to_numpy()
        if straddle.any():
            f.notes.append(f"{int(straddle.sum())} event(s) in neither set: date precision straddles a boundary")
        folds.append(f)
    return folds


def same_day_batches(df: pd.DataFrame, by: str = "regulator", date_col: str = "action_date",
                     precision_col: str | None = "date_precision") -> pd.Series:
    """Size of each event's same-day publication batch per regulator (1 = alone). Month precision is never a batch."""
    day = pd.to_datetime(df[date_col]).dt.normalize()
    size = df.groupby([df[by], day])[by].transform("size")
    if precision_col and precision_col in df:
        size = size.where(df[precision_col].ne("month"), 1)
    return size.astype(int)


def retrieval_corpus_mask(corpus: pd.DataFrame, event_date: pd.Timestamp, event_id: str | None = None, *,
                          id_col: str = "event_id", date_col: str = "action_date",
                          precision_col: str | None = "date_precision") -> pd.Series:
    """RAG leakage guard: only precedents wholly before the evaluated event, and never the event itself."""
    m = strictly_before(corpus, pd.Timestamp(event_date), date_col, precision_col)
    if event_id is not None and id_col in corpus:
        m &= corpus[id_col].ne(event_id)
    return m
