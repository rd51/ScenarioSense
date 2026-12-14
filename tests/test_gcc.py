import datetime as dt

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from scenariosense import paths
from scenariosense.gcc.profile import (
    MIN_HELD_OUT_EVENTS, Article, ArticleIndex, BlockedArticleError, JurisdictionProfile, Rating, Readiness, Tier, assign_tier,
    count_post_cutoff, latest_cutoff_still_valid, load_all_profiles, load_profile,
)


def _r(e, r, v="Full"):
    return Readiness(exposure=e, regulatory=r, evidence=v, provisional=False, basis="test")


def test_tier_rule_is_mechanical():
    assert assign_tier(_r("None", "Full"), True) is Tier.C
    assert assign_tier(_r("Full", "None"), None) is Tier.C
    assert assign_tier(_r("Full", "Full"), True) is Tier.A
    assert assign_tier(_r("Partial", "Full"), False) is Tier.B
    assert assign_tier(_r("Full", "Full"), None) is None


def test_can_validate_and_tier_cannot_be_hand_set():
    raw = yaml.safe_load((paths.JURISDICTIONS_DIR / "uae.yaml").read_text(encoding="utf-8"))
    for k in ("can_validate", "tier"):
        with pytest.raises(ValidationError, match="derived"):
            JurisdictionProfile.model_validate({**raw, k: True})


def test_threshold_matches_h5():
    assert MIN_HELD_OUT_EVENTS == 30


@pytest.fixture(scope="module")
def uae():
    return load_profile("uae")


def test_gate_refuses_blocked_unverified_and_unknown_articles():
    """The Regulatory-agent gate never guesses (tested on a made-up index; UAE has no open blocker since 13 Dec)."""
    ai = ArticleIndex(instrument="test", blocked_topics={"residency": "two candidate articles"}, articles=[
        Article(id="1", title="Known", status="confirmed"),
        Article(id="2", title=None, status="unverified"),
        Article(id="3", title=None, status="blocked")])
    assert ai.require_mappable("1.4").title == "Known"
    for art, topic in [("2", None), ("3", None), ("9", None), ("1", "residency")]:
        with pytest.raises(BlockedArticleError):
            ai.require_mappable(art, topic)


def test_uae_article_index_is_verified_against_the_rulebook(uae):
    ai = uae.regulatory.article_index
    assert ai.verified_against_primary_text and not ai.blocked_topics
    assert ai.mappable_ids() == [str(i) for i in range(1, 21)]
    # the three items CLAUDE.md §11 listed as blockers, as read on the Rulebook on 13 Dec 2026
    assert ai.get("5").title == "Role of Senior Management"
    assert ai.get("7").title == "Internal Control System"
    assert ai.get("17").title == "Enforcement & Sanctions"
    assert ai.require_mappable("8.9", "data_residency").id == "8"
    assert uae.regulatory.data_residency.value["article"] == "8.9"


def test_reporting_tiers_cite_the_right_clauses(uae):
    tiers = {t["hours"]: t["article"] for t in uae.regulatory.reporting_tiers.value["tiers"]}
    assert tiers == {4: "15.2.1", 24: "15.2.2", 72: "15.3"}


@pytest.mark.parametrize("article", ["7", "10", "14", "15.2", "3.4"])
def test_confirmed_articles_map(uae, article):
    assert uae.regulatory.article_index.require_mappable(article).mappable


def _frame(dates, precision="day"):
    return pd.DataFrame({"action_date": pd.to_datetime(dates), "date_precision": precision,
                         "is_enforcement": True, "action_type": "monetary_penalty"})


def test_month_precision_counts_only_if_whole_month_is_after_cutoff():
    ev = _frame(["2025-07-01"], precision="month")  # "July 2025"
    assert count_post_cutoff(ev, dt.date(2025, 6, 30)) == 1
    assert count_post_cutoff(ev, dt.date(2025, 7, 15)) == 0  # could have happened before 15 July


def test_post_cutoff_needs_known_outcome():
    ev = _frame(["2025-08-01", "2025-08-02"])
    ev.loc[1, "is_enforcement"] = False
    assert count_post_cutoff(ev, dt.date(2025, 7, 1)) == 1


def test_latest_valid_cutoff_bisection():
    ev = _frame(pd.date_range("2025-01-01", periods=40, freq="D"))
    c = latest_cutoff_still_valid(ev)
    assert count_post_cutoff(ev, c) >= 30
    assert count_post_cutoff(ev, c + dt.timedelta(days=2)) < 30
    assert latest_cutoff_still_valid(ev.head(20)) is None


def test_only_uae_can_reach_tier_a(events):
    for p in load_all_profiles():
        ev = p.evaluate(events, dt.date(2024, 6, 30))
        if p.code.upper() != "UAE":
            assert ev.tier in (Tier.B, Tier.C) and ev.can_validate is False
            assert p.readiness.provisional


def test_uae_counts_from_data(events, uae):
    ev = uae.evaluate(events, None)
    assert ev.can_validate is None and ev.tier is None  # undetermined until the cutoff is set
    assert ev.monetary_amounts == uae.evidence.documented_monetary_amounts == 176  # 13 title + 163 document (incl. FSRA)
    assert ev.enforcement_actions >= MIN_HELD_OUT_EVENTS
