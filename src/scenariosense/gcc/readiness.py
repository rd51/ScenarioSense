"""Readiness matrix: evaluate every jurisdiction profile against the event table and an LLM cutoff."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from .. import paths
from ..config import get_settings
from .profile import (MIN_HELD_OUT_EVENTS, count_post_cutoff, latest_cutoff_still_valid, load_all_profiles,
                      load_profile)

SENSITIVITY_CUTOFFS = ["2024-06-30", "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31",
                       "2026-03-31", "2026-06-30"]


def _events() -> pd.DataFrame | None:
    return pd.read_parquet(paths.EVENTS_PARQUET) if paths.EVENTS_PARQUET.exists() else None


def _cutoff(cutoff: str | dt.date | None) -> dt.date | None:
    if cutoff is None:
        return get_settings().LLM_TRAINING_CUTOFF
    return cutoff if isinstance(cutoff, dt.date) else dt.date.fromisoformat(cutoff)


def readiness_table(cutoff: str | dt.date | None = None) -> list[dict]:
    ev, c = _events(), _cutoff(cutoff)
    rows = []
    for p in load_all_profiles():
        e = p.evaluate(ev, c)
        rows.append({
            "jurisdiction": p.name, "code": p.code,
            "exposure": p.readiness.exposure.value, "regulatory": p.readiness.regulatory.value,
            "evidence": p.readiness.evidence.value, "ratings_provisional": p.readiness.provisional,
            "enforcement_actions": e.enforcement_actions, "post_cutoff_events": e.post_cutoff_events,
            "can_validate": e.can_validate, "tier": e.tier.value if e.tier else "undetermined (set cutoff)",
            "notes": e.notes,
        })
    return rows


def uae_cutoff_sensitivity() -> dict:
    """How many held-out post-cutoff UAE events remain for candidate LLM cutoffs."""
    ev = _events()
    uae = load_profile("UAE")
    corpus = ev[ev["regulator"].isin(uae.evidence.precedent_regulators) & ev["is_enforcement"].astype(bool)]
    configured = get_settings().LLM_TRAINING_CUTOFF
    cutoffs = sorted(set(SENSITIVITY_CUTOFFS) | ({configured.isoformat()} if configured else set()))
    by = {c: count_post_cutoff(corpus, dt.date.fromisoformat(c)) for c in cutoffs}
    by_reg = {
        c: {r: count_post_cutoff(corpus[corpus["regulator"] == r], dt.date.fromisoformat(c))
            for r in uae.evidence.precedent_regulators}
        for c in cutoffs
    }
    return {"threshold": MIN_HELD_OUT_EVENTS, "post_cutoff_counts": by, "by_regulator": by_reg,
            "configured_cutoff": configured.isoformat() if configured else None,
            "latest_valid_cutoff": latest_cutoff_still_valid(corpus),
            "data_through": str(pd.to_datetime(corpus["action_date"]).max().date())}
