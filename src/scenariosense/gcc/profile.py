"""The nine-field GCC jurisdiction profile (CLAUDE.md §8) as a typed, validated config object.

    A . Exposure    institution_type_mix, asset_concentration          -> S1 covariate-shift reweighting
    B . Regulatory  article_index, critical_operations, reporting_tiers,
                    data_residency                                      -> S3 RAG corpus + S4 Regulatory agent
    C . Evidence    precedent_corpus, monetary_amounts, can_validate    -> decides whether it may validate

A jurisdiction swap injects ONLY at S1/S3/S4; S2/S5/S6 never read a profile, so a swap retrains nothing.

Honesty rules encoded here:
  * can_validate and the tier are DERIVED (>= 30 held-out post-cutoff events with known outcomes); a YAML
    that sets them by hand is rejected.
  * every regulatory fact carries a verification status and a source; BLOCKED / UNVERIFIED articles can
    never be mapped (the Regulatory agent must call ArticleIndex.require_mappable()).
"""

from __future__ import annotations

import datetime as dt
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .. import paths

MIN_HELD_OUT_EVENTS = 30  # same threshold as H5 (CLAUDE.md §8, §9)

INJECTION_POINTS = {
    "exposure": ["S1"],
    "regulatory": ["S3", "S4"],
    "evidence": ["validation gate"],
}
UNTOUCHED_BY_SWAP = ["S2", "S5", "S6"]


class Rating(str, Enum):
    FULL = "Full"
    PARTIAL = "Partial"
    NONE = "None"


class Tier(str, Enum):
    A = "A · Reference"
    B = "B · Deploy-only"
    C = "C · Declared"


class Status(str, Enum):
    CONFIRMED = "confirmed"          # verified by the team against a regulator page / rulebook listing
    LIKELY = "likely"                # one source only
    UNVERIFIED = "unverified"        # inference, no source
    BLOCKED = "blocked"              # conflicting sources - must be resolved before use
    PROVISIONAL = "provisional"      # landscape assessment, not data-verified
    NOT_COLLECTED = "not_collected"  # nothing gathered yet (a finding, not a failure)
    DERIVED = "derived"              # computed from data/processed at evaluation time


class BlockedArticleError(RuntimeError):
    """Raised when something tries to map a claim to an article that is blocked or unverified."""


class Sourced(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: Any = None
    status: Status
    source: str | None = None
    note: str | None = None


class Article(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str | None = None
    status: Status
    note: str | None = None
    sub_clauses: dict[str, str] = Field(default_factory=dict)

    @property
    def mappable(self) -> bool:
        return self.status == Status.CONFIRMED


class ArticleIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instrument: str | None = None
    status_of_instrument: str | None = None
    n_articles: int | None = None
    annexes: list[str] = Field(default_factory=list)
    articles: list[Article] = Field(default_factory=list)
    blocked_topics: dict[str, str] = Field(default_factory=dict)
    verified_against_primary_text: bool = False
    source: str | None = None
    note: str | None = None

    def get(self, article_id: str) -> Article | None:
        top = article_id.split(".")[0]
        return next((a for a in self.articles if a.id == top), None)

    def require_mappable(self, article_id: str, topic: str | None = None) -> Article:
        """Gate for the Regulatory agent / commutator Jaccard term. Never guesses."""
        if topic and topic in self.blocked_topics:
            raise BlockedArticleError(f"topic '{topic}' is blocked: {self.blocked_topics[topic]}")
        a = self.get(article_id)
        if a is None:
            raise BlockedArticleError(f"article {article_id} is not in the {self.instrument} index")
        if not a.mappable:
            raise BlockedArticleError(f"article {a.id} is {a.status.value}: {a.note or 'no verified title'}")
        return a

    def mappable_ids(self) -> list[str]:
        return [a.id for a in self.articles if a.mappable]


class Exposure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    institution_type_mix: Sourced
    asset_concentration: Sourced


class Regulatory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    regulators: list[str]
    article_index: ArticleIndex
    critical_operations: Sourced
    reporting_tiers: Sourced
    data_residency: Sourced


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    precedent_regulators: list[str] = Field(default_factory=list,
                                            description="regulators in events.parquet that form the corpus")
    documented_precedent_count: int | None = None
    documented_monetary_amounts: int | None = None
    note: str | None = None


class Readiness(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exposure: Rating
    regulatory: Rating
    evidence: Rating
    provisional: bool
    basis: str


class JurisdictionProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    name: str
    country_iso3: str
    overlays: list[str] = Field(default_factory=list)
    exposure: Exposure
    regulatory: Regulatory
    evidence: Evidence
    readiness: Readiness
    open_items: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _no_hand_set_derived(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for k in ("can_validate", "tier"):
                if k in data or k in (data.get("evidence") or {}):
                    raise ValueError(f"'{k}' is derived from data by evaluate(); do not set it by hand")
        return data

    # ---------------------------------------------------------------- derivation
    def evaluate(self, events: pd.DataFrame | None, cutoff: dt.date | None,
                 min_events: int = MIN_HELD_OUT_EVENTS) -> "ProfileEvaluation":
        corpus = (events[events["regulator"].isin(self.evidence.precedent_regulators)]
                  if events is not None and len(self.evidence.precedent_regulators) else pd.DataFrame())
        enf = corpus[corpus["is_enforcement"].astype(bool)] if len(corpus) else corpus
        n_amounts = int(enf["amount"].notna().sum()) if len(enf) else 0
        n_single = int((enf["amount"].notna() & ~enf["amount_is_aggregate"].astype(bool)).sum()) if len(enf) else 0
        post = count_post_cutoff(enf, cutoff) if cutoff else None
        if post is not None:
            can_validate = post >= min_events
        elif len(enf) < min_events:  # fewer events in total than the threshold: false under ANY cutoff
            can_validate = False
        else:
            can_validate = None
        tier = assign_tier(self.readiness, can_validate)
        notes = []
        if self.evidence.documented_precedent_count is not None and len(corpus):
            if len(enf) != self.evidence.documented_precedent_count:
                notes.append(f"documented precedent_corpus={self.evidence.documented_precedent_count} but data has "
                             f"{len(corpus)} rows / {len(enf)} distinct enforcement actions")
        if self.evidence.documented_monetary_amounts is not None and len(enf):
            if n_amounts != self.evidence.documented_monetary_amounts:
                notes.append(f"documented monetary_amounts={self.evidence.documented_monetary_amounts}, data has "
                             f"{n_amounts}")
        if cutoff is None:
            notes.append("LLM_TRAINING_CUTOFF not set - can_validate undetermined")
        return ProfileEvaluation(
            code=self.code, cutoff=cutoff, precedent_rows=int(len(corpus)), enforcement_actions=int(len(enf)),
            monetary_amounts=n_amounts, single_entity_amounts=n_single, post_cutoff_events=post,
            can_validate=can_validate, tier=tier, readiness=self.readiness, notes=notes,
        )


class ProfileEvaluation(BaseModel):
    code: str
    cutoff: dt.date | None
    precedent_rows: int
    enforcement_actions: int
    monetary_amounts: int
    single_entity_amounts: int
    post_cutoff_events: int | None
    can_validate: bool | None
    tier: Tier | None
    readiness: Readiness
    notes: list[str]


def count_post_cutoff(events: pd.DataFrame, cutoff: dt.date) -> int:
    """Held-out post-cutoff events with a KNOWN OUTCOME (pre-registered operationalisation):
    an enforcement action (the regulator's published outcome) dated strictly after the cutoff.
    Month-precision dates count only if the whole month is after the cutoff (conservative): the event could
    have happened on the month's first day, so the first day is what is compared."""
    if events is None or not len(events):
        return 0
    d = pd.to_datetime(events["action_date"])
    is_month = events["date_precision"].astype(str).eq("month").to_numpy()
    month_start = d.dt.to_period("M").dt.start_time.to_numpy()
    effective = pd.Series(d.to_numpy(), index=events.index).where(~is_month, month_start)
    known_outcome = events["is_enforcement"].astype(bool) & events["action_type"].notna()
    return int(((effective > pd.Timestamp(cutoff)) & known_outcome).sum())


def latest_cutoff_still_valid(events: pd.DataFrame, min_events: int = MIN_HELD_OUT_EVENTS) -> dt.date | None:
    """Latest LLM cutoff for which >= min_events post-cutoff events remain (None if never)."""
    if events is None or len(events) < min_events:
        return None
    lo, hi = pd.Timestamp("1990-01-01"), pd.Timestamp(events["action_date"].max())
    if count_post_cutoff(events, lo.date()) < min_events:
        return None
    while (hi - lo).days > 1:
        mid = lo + (hi - lo) / 2
        if count_post_cutoff(events, mid.date()) >= min_events:
            lo = mid
        else:
            hi = mid
    return lo.date()


def assign_tier(r: Readiness, can_validate: bool | None) -> Tier | None:
    """Mechanical tiering (CLAUDE.md §8): C if exposure or regulatory is None; A iff can_validate; else B."""
    if r.exposure == Rating.NONE or r.regulatory == Rating.NONE:
        return Tier.C
    if can_validate is None:
        return None
    return Tier.A if can_validate else Tier.B


def load_profile(code: str) -> JurisdictionProfile:
    f = paths.JURISDICTIONS_DIR / f"{code.lower()}.yaml"
    if not f.exists():
        raise FileNotFoundError(f"no jurisdiction profile {f}")
    return JurisdictionProfile.model_validate(yaml.safe_load(f.read_text(encoding="utf-8")))


def load_all_profiles() -> list[JurisdictionProfile]:
    order = ["uae", "saudi_arabia", "qatar", "bahrain", "kuwait", "oman"]
    files = {p.stem: p for p in Path(paths.JURISDICTIONS_DIR).glob("*.yaml")}
    return [load_profile(k) for k in order if k in files] + [
        load_profile(k) for k in sorted(files) if k not in order]
