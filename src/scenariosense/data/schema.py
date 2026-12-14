"""The canonical event schema (one row = one public regulatory / enforcement action) and its validator.

The nine fields requested for Phase 1 come first; everything after them is provenance or quality
metadata that keeps every row honest and traceable (CLAUDE.md §12 golden rules).
"""

from __future__ import annotations

import pandas as pd

from .basel import BASEL_L1

# (column, pandas dtype, description)
SCHEMA: list[tuple[str, str, str]] = [
    # --- the nine core fields ---
    ("entity", "string", "Sanctioned party as published; '(anonymised)' when the regulator withholds it"),
    ("entity_type", "string", "Fine-grained party type (e.g. exchange_house, foreign_bank_branch, individual)"),
    ("regulator", "string", "Issuing regulator (CBUAE, DFSA, VARA, FinCEN, FRB, OCC, SEC, CFPB)"),
    ("action_date", "datetime64[ns]", "Date the action was issued/effective (see date_precision)"),
    ("basel_L1_label", "string", "Basel L1 code (IF/EF/EPWS/CPBP/DPA/BDSF/EDPM) or null; see basel_L1_label_source"),
    ("amount", "float64", "Monetary amount as published, original currency; null if none published"),
    ("currency", "string", "ISO currency of amount (AED, USD) or null"),
    ("description", "string", "All text the source gives about the action (title/detail/category)"),
    ("source_url", "string", "Best retrievable URL for this row (document if verified, else listing page)"),
    # --- identity / transfer role ---
    ("event_id", "string", "Stable content hash of the raw record: <REG>-<sha1[:12]>"),
    ("jurisdiction", "string", "UAE | UAE-DIFC | UAE-Dubai-VARA | US"),
    ("country_iso3", "string", "ARE | USA"),
    ("domain_role", "string", "uae_retrieval_and_test (L1+L3: never trains a severity tail) | train_domain"),
    # --- entity / action detail ---
    ("entity_is_named", "boolean", "False when the regulator anonymised the party"),
    ("entity_sector", "string", "Coarse sector used for exposure mix / covariate-shift reweighting"),
    ("n_entities", "Int64", "Number of parties covered by the action (aggregate actions > 1)"),
    ("date_precision", "string", "day | month (DFSA publishes month only; stored as the 1st of the month)"),
    ("action_type", "string", "Canonical action type(s), ';'-joined"),
    ("is_enforcement", "boolean", "False for guidance/summit news that sits on an enforcement page"),
    ("basel_L1_label_source", "string", "weak_keyword_v1 | null. Phase 1 has NO gold labels for enforcement rows"),
    ("basel_L1_rule", "string", "Which weak rule fired"),
    ("basel_L1_candidates", "string", "Every code any rule matched (';'-joined) - >1 means ambiguous"),
    ("amount_usd", "float64", "USD equivalent: USD as is; AED / 3.6725 (official peg). Nominal, not CPI-adjusted"),
    ("amount_is_aggregate", "boolean", "True when one amount covers several parties"),
    ("amount_source", "string", "Where the amount was read (title | action_field | occ_export | listing_description | document: the operative sentence of the regulator's own decision document)"),
    ("amount_kind", "string", "penalty | restitution | unspecified; null when no amount. Severity models use "
                              "'penalty' only unless a result says otherwise"),
    ("description_is_thin", "boolean", "True when the text names the party/action but not the conduct"),
    ("source_url_kind", "string", "document | press_release | listing_page"),
    ("source_url_raw", "string", "URL exactly as scraped (may be wrong - see source_url_flag)"),
    ("source_url_flag", "string", "Null if fine; else why source_url_raw was not trusted"),
    ("source_file", "string", "data/raw file the row came from"),
    ("source_sha256", "string", "SHA-256 of that raw file"),
    ("quality_flags", "string", "';'-joined data-quality notes for this row"),
    ("is_synthetic", "boolean", "Always False: synthetic rows never enter data/raw or this table"),
]

COLUMNS = [c for c, _, _ in SCHEMA]
DTYPES = {c: t for c, t, _ in SCHEMA}

UAE_REGULATORS = {"CBUAE", "DFSA", "VARA", "FSRA"}   # FSRA = ADGM (added 14 Dec 2026)
AMOUNT_KINDS = {"penalty", "restitution", "unspecified"}
DOMAIN_ROLE_UAE = "uae_retrieval_and_test"
DOMAIN_ROLE_TRAIN = "train_domain"


class SchemaError(ValueError):
    pass


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    out = df[COLUMNS].copy()
    for c, t in DTYPES.items():
        out[c] = out[c].astype(t)
    return out


def validate(df: pd.DataFrame) -> list[str]:
    """Hard checks. Returns [] or raises SchemaError listing every violation."""
    errs: list[str] = []
    if list(df.columns) != COLUMNS:
        errs.append("column order/names differ from SCHEMA")
    if df["event_id"].isna().any() or df["event_id"].duplicated().any():
        errs.append("event_id must be non-null and unique")
    for c in ("regulator", "entity", "description", "source_url", "source_file", "source_sha256"):
        if df[c].isna().any() or (df[c].astype(str).str.strip() == "").any():
            errs.append(f"{c} has null/blank values (every stored row must carry it)")
    if not df["source_url"].astype(str).str.match(r"^https?://").all():
        errs.append("source_url must be an http(s) URL on every row")
    bad_lab = set(df["basel_L1_label"].dropna()) - set(BASEL_L1)
    if bad_lab:
        errs.append(f"unknown Basel codes {bad_lab}")
    lab = df["basel_L1_label"].notna()
    if (df.loc[lab, "basel_L1_label_source"].isna()).any():
        errs.append("every label needs basel_L1_label_source")
    if (df["basel_L1_label_source"].dropna() == "gold").any():
        errs.append("no gold labels may be asserted by the normaliser")
    amt = df["amount"].notna()
    kinds = df.loc[amt, "amount_kind"]
    if kinds.isna().any() or not kinds.isin(AMOUNT_KINDS).all():
        errs.append(f"amount_kind must be one of {sorted(AMOUNT_KINDS)} wherever an amount is present")
    if df.loc[~amt, "amount_kind"].notna().any():
        errs.append("amount_kind must be null where there is no amount")
    if (df.loc[amt, "amount"] <= 0).any():
        errs.append("amounts must be > 0 when present (non-monetary actions carry null)")
    if df.loc[amt, "currency"].isna().any():
        errs.append("currency missing where amount present")
    if df["is_synthetic"].any():
        errs.append("synthetic rows present in the real-event table")
    uae = df["regulator"].isin(UAE_REGULATORS)
    if (df.loc[uae, "domain_role"] != DOMAIN_ROLE_UAE).any() or (df.loc[~uae, "domain_role"] == DOMAIN_ROLE_UAE).any():
        errs.append("domain_role inconsistent with regulator (UAE must be retrieval/test only - L3)")
    if not df["date_precision"].dropna().isin(["day", "month"]).all():
        errs.append("date_precision must be day|month")
    if errs:
        raise SchemaError("; ".join(errs))
    return errs
