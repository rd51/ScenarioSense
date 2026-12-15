import pandas as pd
import pytest

from scenariosense.data import schema
from scenariosense.data.normalise import _fed_amounts


# ----------------------------------------------------------------------------- parsers (no data needed)

@pytest.mark.parametrize("text,expected", [
    ("Civil Money Penalty $5,000,000", [5_000_000.0]),
    ("Civil Money Penalty, $54.75 million", [54_750_000.0]),
    ("Civil Money Penalty,  $3 million", [3_000_000.0]),
    ("Civil Money Penalty 87,500", [87_500.0]),
    ("Prohibition from Banking, Civil Money Penalty $10,000", [10_000.0]),
    ("Written Agreement", []),
])
def test_fed_amount_parser(text, expected):
    assert _fed_amounts(text) == expected


# ----------------------------------------------------------------------------- built event table

def test_built_table_passes_schema(events):
    assert schema.validate(events) == []


def test_schema_rejects_synthetic_rows_and_bad_urls(events):
    bad = events.head(5).copy()
    bad.loc[bad.index[0], "is_synthetic"] = True
    bad.loc[bad.index[1], "source_url"] = "DNE"
    with pytest.raises(schema.SchemaError) as e:
        schema.validate(bad)
    assert "synthetic" in str(e.value) and "http" in str(e.value)


def test_every_row_has_provenance(events):
    assert events["source_url"].str.match(r"^https?://").all()
    assert events["source_sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert not events["is_synthetic"].any()


def test_uae_rows_are_test_and_retrieval_only(events):
    uae = events["regulator"].isin(schema.UAE_REGULATORS)
    assert (events.loc[uae, "domain_role"] == schema.DOMAIN_ROLE_UAE).all()
    assert (events.loc[~uae, "domain_role"] == schema.DOMAIN_ROLE_TRAIN).all()


def test_no_label_claims_to_be_gold(events):
    src = events["basel_L1_label_source"].dropna().str.lower()
    assert not src.str.contains("gold").any()


def test_cbuae_title_amounts_are_the_documented_13_and_all_confirmed(events):
    cb = events[(events["regulator"] == "CBUAE") & (events["amount_source"] == "title")]
    assert len(cb) == 13
    assert int(cb["amount_is_aggregate"].sum()) == 3
    assert (cb["currency"] == "AED").all() and (cb["amount_kind"] == "penalty").all()
    assert cb["quality_flags"].str.contains("amount_confirmed_by_document").all()   # the PDF says the same


def test_uae_amounts_come_from_titles_or_the_regulators_own_documents(events):
    uae = events[events["regulator"].isin(schema.UAE_REGULATORS) & events["amount"].notna()]
    assert set(uae["amount_source"]) <= {"title", "document"}
    assert set(uae["regulator"]) <= {"CBUAE", "DFSA", "FSRA"}             # VARA publishes none
    doc = uae[uae["amount_source"] == "document"]
    assert (doc.loc[doc.regulator == "DFSA", "currency"] == "USD").all()
    assert (doc.loc[doc.regulator == "CBUAE", "currency"] == "AED").all()
    fsra = doc[doc.regulator == "FSRA"]
    assert set(fsra["currency"]) <= {"AED", "USD"}                       # Final Notices in USD, CRS/FATCA in AED
    assert (fsra.loc[fsra.quality_flags.str.contains("tax_reporting_penalty", na=False), "currency"] == "AED").all()
    assert (doc["amount_kind"] == "penalty").all() and (doc["amount"] >= 1000).all()
    assert doc["source_url"].str.match(r"^https?://").all()
    assert (uae["domain_role"] == schema.DOMAIN_ROLE_UAE).all()          # still test-only (L3)


def test_event_ids_unique_and_prefixed(events):
    assert events["event_id"].is_unique
    assert events["event_id"].str.fullmatch(r"[A-Za-z]+-[0-9a-f]{12}").all()


def test_non_enforcement_rows_carry_no_label(events):
    non = events[~events["is_enforcement"]]
    assert len(non) > 0
    assert non["basel_L1_label"].isna().all()


def test_restitution_never_counted_as_penalty(events):
    occ = events[events["regulator"] == "OCC"]
    rest = occ[occ["action_type"].str.contains("restitution", na=False) & occ["amount"].notna()]
    assert len(rest) > 0 and (rest["amount_kind"] == "restitution").all()
    pen = events[events["amount_kind"] == "penalty"]
    assert not pen["action_type"].str.contains("restitution", na=False).any()


def test_derived_occ_links_never_become_source_url(events):
    occ = events[events["regulator"] == "OCC"]
    derived = occ["quality_flags"].fillna("").str.contains("derived_pdf_url_unverified")
    assert derived.any()
    assert (occ.loc[derived, "source_url_kind"] == "listing_page").all()


def test_fed_action_types_are_controlled_vocabulary(events):
    acts = set(events.loc[events["regulator"] == "FRB", "action_type"].dropna().str.split(";").explode())
    allowed = {"monetary_penalty", "cease_and_desist", "written_agreement", "prohibition", "section_19_letter",
               "prompt_corrective_action", "notice_of_intent", "suspension", "order_to_terminate_activities",
               "consent_order", "modification", "interlocutory_review", "amendment", "unmapped"}
    assert acts <= allowed, acts - allowed


def test_weak_labels_do_not_come_from_party_names(events):
    """A party called '... Marketing LLC' must not earn a market-conduct label: every fired rule must still match
    the description once the party name is removed."""
    from scenariosense.data.basel import WEAK_RULES_V1

    rules = {r.name: r.pattern for r in WEAK_RULES_V1}
    named = events[events["entity"].str.contains("Marketing|Advertising|Fiduciary|Fraud", case=False, na=False)]
    assert len(named) > 0
    for _, r in named.iterrows():
        rid = r["basel_L1_rule"]
        if pd.isna(rid) or rid not in rules:
            continue
        text = str(r["description"]).replace(str(r["entity"]), " ")
        assert rules[rid].search(text), f"{r['event_id']}: rule {rid} only matches the party name"


def test_dates_parse(events):
    enf = events[events["is_enforcement"]]
    assert pd.api.types.is_datetime64_any_dtype(enf["action_date"])
    assert enf["action_date"].notna().all()
