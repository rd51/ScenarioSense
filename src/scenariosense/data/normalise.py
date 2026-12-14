"""Normalise every raw enforcement file into ONE event table: data/processed/events.parquet.

One adapter per source maps raw columns onto the canonical schema (schema.py). Adapters only use text
the source actually published - they never inject keywords (the v0 normaliser appended "bank secrecy act
anti-money laundering" to every FinCEN row, which made its own keyword labeller fire; that is removed).

Run:  python -m scenariosense build-events
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .. import paths
from ..logging_utils import get_logger
from ..repro import sha256_file
from . import schema
from .basel import WEAK_LABEL_SOURCE, weak_label

log = get_logger("data.normalise")

AED_PER_USD = 3.6725  # official CBUAE peg since 1997
BUILD_VERSION = "normalise_v1"

LISTING = {
    "CBUAE": "https://www.centralbank.ae/en/our-operations/enforcement/",
    "DFSA": "https://www.dfsa.ae/what-we-do/enforcement/regulatory-actions",
    "VARA": "https://www.vara.ae/en/enforcement",
    "FSRA": "https://www.adgm.com/operating-in-adgm/additional-obligations-of-financial-services-entities/enforcement/regulatory-actions",
    "FinCEN": "https://www.fincen.gov/news-room/enforcement-actions",
    "FRB": "https://www.federalreserve.gov/supervisionreg/enforcementactions.htm",
    "OCC": "https://apps.occ.gov/EASearch",
    "SEC": "https://www.sec.gov/enforcement-litigation/litigation-releases",
    "CFPB": "https://www.consumerfinance.gov/enforcement/actions/",
}

SECTOR_OF_TYPE = {
    "bank": "banking", "foreign_bank_branch": "banking", "banking_organization": "banking",
    "depository_institution": "banking", "national_bank_or_fsa": "banking",
    "exchange_house": "money_transfer_fx", "hawala_provider": "money_transfer_fx",
    "money_services_business": "money_transfer_fx",
    "insurer": "insurance", "takaful_insurer": "insurance", "insurance_broker": "insurance",
    "insurance_agent": "insurance",
    "finance_company": "finance_company",
    "brokerage": "securities_investment", "securities_firm": "securities_investment",
    "unlicensed_va_business": "virtual_assets", "vasp": "virtual_assets",
    "casino": "casino_gaming", "precious_metals_dealer": "other",
    "individual": "individual", "individual_probable": "individual",
    "not_applicable": "not_applicable", "unknown": "unknown",
}

_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_MULTI = re.compile(
    r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:[a-z]+\s+){0,2}?"
    r"(banks|exchange houses|branches|insurance companies|insurance brokers|hawala providers|finance companies)\b",
    re.I,
)
_VA_NAME = re.compile(r"binance|bittrex|paxful|\bcoin|crypto|bitcoin|\bbtc\b|blockchain|tether|okx|kucoin|bitmex", re.I)


# ----------------------------------------------------------------------------- helpers

def _event_id(regulator: str, raw: dict) -> str:
    payload = json.dumps({k: (None if pd.isna(v) else str(v)) for k, v in raw.items()}, sort_keys=True,
                         ensure_ascii=False)
    return f"{regulator}-{hashlib.sha1(f'{regulator}|{payload}'.encode('utf-8')).hexdigest()[:12]}"


def _n_entities(text: str) -> int:
    hits = _MULTI.findall(text or "")
    if not hits:
        return 1
    total = 0
    for n, _ in hits:
        total += int(n) if n.isdigit() else _NUM_WORDS.get(n.lower(), 1)
    return max(total, 1)


def _parse_money(text: str) -> float | None:
    """'AED 10.7 Million' -> 10_700_000; 'AED 200,000,000' -> 2e8; '$1,000' -> 1000."""
    m = re.search(r"(?:AED|\$|USD)\s*([\d,]+(?:\.\d+)?)\s*(million|billion|m|bn)?\b", text or "", re.I)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    unit = (m.group(2) or "").lower()
    return v * (1e9 if unit in ("billion", "bn") else 1e6 if unit in ("million", "m") else 1)


def _flags(*items: str | None) -> str | None:
    s = ";".join(i for i in items if i)
    return s or None


LABEL_TEXT = "_label_text"  # internal: the conduct text the weak labeller may read (never party names)


def _base(n: int, **const) -> dict:
    return {c: [const.get(c)] * n for c in [*schema.COLUMNS, LABEL_TEXT]}


# ----------------------------------------------------------------------------- CBUAE

def _cbuae_entity(title: str) -> tuple[str, bool]:
    m = re.search(r"(?:Licence(?: And Registration)? Of|Sanction On)\s+[“\"]?(.+?)[”\"]?(?:\s+And Imposes.*)?$", title)
    if m:
        cand = m.group(1).strip()
        if not re.match(r"^(?:A|An|The|\d+|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven)\b", cand):
            return cand, True
    return "(anonymised)", False


def _cbuae_types(title: str) -> list[str]:
    t = title.lower()
    if re.search(r"\bguidance\b|\bsummit\b", t):
        return ["not_applicable"]
    if "individual" in t:
        return ["individual"]
    out: list[str] = []
    if "hawala" in t:
        out.append("hawala_provider")
    if re.search(r"\bexchange\b", t):
        out.append("exchange_house")
    if "takaful" in t:
        out.append("takaful_insurer")
    if re.search(r"insurance brokers?\b", t):
        out.append("insurance_broker")
    if "insurance agent" in t:
        out.append("insurance_agent")
    if re.search(r"insurance compan|insurer\b", t) and "takaful_insurer" not in out:
        out.append("insurer")
    if re.search(r"foreign banks?\b", t):
        out.append("foreign_bank_branch")
    elif re.search(r"\bbanks?\b", t):
        out.append("bank")
    if "finance compan" in t:
        out.append("finance_company")
    if "brokerage" in t:
        out.append("brokerage")
    return out or ["unknown"]


def _cbuae_actions(title: str) -> list[str]:
    t = title.lower()
    acts: list[str] = []
    if re.search(r"financial (?:sanction|penalt)", t):
        acts.append("monetary_penalty")
    if re.search(r"administrative (?:and financial )?sanction", t):
        acts.append("administrative_sanction")
    if re.search(r"\bimposes (?:sanctions|monitoring)\b", t) and not acts:
        acts.append("sanction_unspecified")
    if "monitoring" in t:
        acts.append("monitoring")
    if re.search(r"revok|cancels the licence", t):
        acts.append("licence_revocation")
    if "suspend" in t:
        acts.append("suspension")
    if "onboarding" in t or "prohibits" in t:
        acts.append("restriction")
    if "removes the board" in t:
        acts.append("board_removal")
    if re.search(r"\bguidance\b", t):
        acts.append("guidance_publication")
    if re.search(r"\bsummit\b", t):
        acts.append("event_news")
    return list(dict.fromkeys(acts)) or ["unspecified"]


def adapt_cbuae(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    n = len(df)
    o = _base(n, regulator="CBUAE", jurisdiction="UAE", country_iso3="ARE", currency=None,
              source_file=f"data/raw/{file.name}", source_sha256=sha, is_synthetic=False)
    for i, r in enumerate(df.to_dict("records")):
        title = str(r["title"]).strip()
        ent, named = _cbuae_entity(title)
        types = _cbuae_types(title)
        acts = _cbuae_actions(title)
        is_enf = types != ["not_applicable"]
        n_ent = _n_entities(title)
        qf: list[str | None] = []
        amt = r.get("amount_aed")
        amt = None if pd.isna(amt) else round(float(amt), 2)
        title_amt = _parse_money(title)
        if amt is not None and title_amt is not None and abs(amt - title_amt) > 0.005 * title_amt:
            qf.append(f"amount_mismatch_title({title_amt:.0f})")
        if amt is None and title_amt is not None:
            amt = round(title_amt, 2)
            qf.append("amount_parsed_from_title")
        if amt is None and "monetary_penalty" in acts:
            qf.append("amount_not_in_title(press_release_pdf_not_parsed)")
        if not is_enf:
            qf.append("not_an_enforcement_action(guidance_or_event_news)")
            ent = "(none: non-enforcement item)"
            acts = [a for a in acts if a in ("guidance_publication", "event_news")]
        raw_url = r.get("document_url")
        raw_url = None if pd.isna(raw_url) or not str(raw_url).strip() else str(raw_url).strip()
        url_flag = None
        if raw_url:
            url_flag = ("unverified_pdf_link: scraper paired page PDFs to rows by position; this link does not "
                        "name this press release")
        if r.get("entity_type") and str(r.get("entity_type")) != "nan":
            qf.append(f"scraper_entity_type={r['entity_type']}")
        sector = (SECTOR_OF_TYPE.get(types[0], "unknown") if len(types) == 1 else "multiple")
        o["entity"][i] = ent
        o["entity_is_named"][i] = named
        o["entity_type"][i] = ";".join(types)
        o["entity_sector"][i] = sector
        o["n_entities"][i] = n_ent
        o["action_date"][i] = pd.to_datetime(r["date"], format="%d %B %Y", errors="coerce")
        o["date_precision"][i] = "day"
        o["action_type"][i] = ";".join(acts)
        o["is_enforcement"][i] = is_enf
        o["amount"][i] = amt
        o["currency"][i] = "AED" if amt is not None else None
        o["amount_source"][i] = "title" if amt is not None else None
        o["amount_kind"][i] = "penalty" if amt is not None else None
        o["amount_is_aggregate"][i] = bool(amt is not None and n_ent > 1)
        o["description"][i] = title
        o[LABEL_TEXT][i] = title.replace(ent, " ") if named else title
        o["source_url"][i] = LISTING["CBUAE"]
        o["source_url_kind"][i] = "listing_page"
        o["source_url_raw"][i] = raw_url
        o["source_url_flag"][i] = url_flag
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("CBUAE", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- DFSA

_DFSA_ACTION = {
    "Decision Notice": "decision_notice",
    "Enforceable Undertaking": "enforceable_undertaking",
    "RAC Decision": "regulatory_appeals_committee_decision",
    "FMT Decision": "financial_markets_tribunal_decision",
    "Administrative Fine": "monetary_penalty",
    "Administrative Censure": "censure",
    "Consent Order": "consent_order",
    "Notice of Withdrawal of Authorisation and Licence": "licence_revocation",
    "Notice of Authorised Individual Suspension": "suspension",
    "Notice of Cancellation of Registration": "registration_cancellation",
    "Notice of Restriction": "restriction",
    "Notice of Withdrawal of Authorised Individual Status": "authorisation_withdrawal",
}
_CORP = re.compile(
    r"\b(limited|ltd|llc|llp|plc|pjsc|psc|sas|s\.a\.|inc|corp|company|co\.|bank|capital|fund|partners|management|"
    r"services|trading|office|branch|group|holdings|advisors|advisers|investments?|fintech|wealth|broking|"
    r"securities|insurance|accountants|marketing|sdn bhd|bhd|a firm|young|arqaam)\b|\(|&", re.I)


_ANON_INDIV = re.compile(r"^(an |the )?(authorised )?individual$", re.I)


def _dfsa_party(title: str) -> tuple[str, bool]:
    """'DFSA vs Ernst & Young' -> ('Ernst & Young', True); 'Authorised Individual' -> anonymised."""
    name = re.sub(r"^DFSA\s+v(?:s|\.)?\s+", "", title.strip(), flags=re.I)
    if _ANON_INDIV.match(name) or name.lower() == "a firm":
        return name, False
    return name, True


def _dfsa_type_sector(name: str) -> tuple[str, str, str | None]:
    if _ANON_INDIV.match(name) or re.match(r"^(mr|ms|mrs|dr|miss|he)\.?\s", name, re.I):
        return "individual", "individual", None
    if _CORP.search(name):
        n = name.lower()
        if re.search(r"\bbank\b", n):
            return "difc_firm", "banking", None
        if "insurance" in n or "broking" in n:
            return "difc_firm", "insurance", "sector_from_name_heuristic"
        if re.search(r"accountants|kpmg|\bey\b|law llp|audit", n):
            return "difc_firm", "professional_services", "sector_from_name_heuristic"
        if re.search(r"capital|wealth|asset|fund|securities|investment|trading|markets|management|advis|fintech", n):
            return "difc_firm", "securities_investment", "sector_from_name_heuristic"
        return "difc_firm", "other", None
    return "individual_probable", "individual", "party_type_inferred(no honorific, no corporate token)"


def adapt_dfsa(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    n = len(df)
    o = _base(n, regulator="DFSA", jurisdiction="UAE-DIFC", country_iso3="ARE", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount=None, currency=None, amount_source=None,
              amount_is_aggregate=False, n_entities=1, is_enforcement=True, date_precision="month",
              description_is_thin=True, source_url_kind="document")
    url_counts = df["document_url"].value_counts()
    for i, r in enumerate(df.to_dict("records")):
        name, named = _dfsa_party(str(r["title"]))
        cat = str(r["category"]).strip()
        etype, sector, hflag = _dfsa_type_sector(name)
        qf = [hflag, "conduct_not_in_listing(decision_notice_pdf_not_parsed)"]
        act = _DFSA_ACTION.get(cat)
        if act is None:
            act = "other"
            qf.append(f"unmapped_category={cat}")
        if act == "monetary_penalty":
            qf.append("amount_in_document_not_extracted")
        url = str(r["document_url"]).strip()
        if url_counts.get(r["document_url"], 0) > 1:
            qf.append("document_url_shared_with_another_row")
        o["entity"][i] = name
        o["entity_is_named"][i] = named
        o["entity_type"][i] = etype
        o["entity_sector"][i] = sector
        o["action_date"][i] = pd.to_datetime(r["date_issued"], format="%b %Y", errors="coerce")
        o["action_type"][i] = act
        o["description"][i] = f"DFSA {cat}: {str(r['title']).strip()}"
        o[LABEL_TEXT][i] = ""  # the listing states no conduct; labels need the decision-notice text
        o["source_url"][i] = url
        o["source_url_raw"][i] = url
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("DFSA", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- FSRA (ADGM)

_FSRA_ACTION = {
    "Final Notice": "final_notice",
    "Decision Notice": "decision_notice",
    "Decision Notice (Subject to appeal)": "decision_notice_subject_to_appeal",
    "Enforceable Undertaking": "enforceable_undertaking",
    "CRS Penalty Notice": "tax_reporting_penalty",
    "FATCA Penalty Notice": "tax_reporting_penalty",
    "CRS / FATCA Penalty Notice": "tax_reporting_penalty",
    "Notice of Financial Penalty": "monetary_penalty",
    "Censure": "censure",
    "Settlement Agreement": "settlement",
    "Supervisory Notice": "supervisory_notice",
}


def adapt_fsra(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    """ADGM FSRA listing: date (day), headline, party, category, notice PDF. Conduct and amount are in the PDF."""
    n = len(df)
    o = _base(n, regulator="FSRA", jurisdiction="UAE-ADGM", country_iso3="ARE", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount=None, currency=None, amount_source=None,
              amount_is_aggregate=False, n_entities=1, is_enforcement=True, date_precision="day",
              description_is_thin=False, source_url_kind="document")
    for i, r in enumerate(df.to_dict("records")):
        name = str(r.get("person") or "").strip() or "(unnamed)"
        named = not re.fullmatch(r"(person|individual|firm) [a-z]|\(unnamed\)", name, re.I)
        cat = str(r.get("category") or "").strip()
        act = _FSRA_ACTION.get(cat)
        qf = []
        if act is None:
            act = "other"
            qf.append(f"unmapped_category={cat}")
        if act == "tax_reporting_penalty":
            qf.append("tax_reporting_penalty(CRS/FATCA)")
        if act == "decision_notice_subject_to_appeal":
            qf.append("subject_to_appeal")
        etype, sector, hflag = _dfsa_type_sector(name)
        qf.append(hflag)
        title = str(r.get("title") or "").strip()
        o["entity"][i] = name
        o["entity_is_named"][i] = named
        o["entity_type"][i] = etype.replace("difc_firm", "adgm_firm")
        o["entity_sector"][i] = sector
        o["action_date"][i] = pd.to_datetime(str(r.get("date") or ""), format="%d %b %Y", errors="coerce")
        o["action_type"][i] = act
        o["description"][i] = f"ADGM FSRA {cat}: {title} ({name})"
        o[LABEL_TEXT][i] = title
        url = str(r.get("document_url") or "").strip()
        o["source_url"][i] = url or LISTING["FSRA"]
        o["source_url_raw"][i] = url or None
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("FSRA", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- VARA

def adapt_vara(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    n = len(df)
    o = _base(n, regulator="VARA", jurisdiction="UAE-Dubai-VARA", country_iso3="ARE",
              source_file=f"data/raw/{file.name}", source_sha256=sha, is_synthetic=False, amount=None,
              currency=None, amount_source=None, amount_is_aggregate=False, n_entities=1, is_enforcement=True,
              date_precision="day", description_is_thin=False, entity_sector="virtual_assets",
              entity_is_named=True, source_url=LISTING["VARA"], source_url_kind="listing_page")
    date_counts = df["date"].value_counts()
    for i, r in enumerate(df.to_dict("records")):
        cat, det, enf = (str(r[k]).strip() for k in ("category", "detail", "enforcement_type"))
        acts = []
        e = enf.lower()
        if "cease" in e:
            acts.append("cease_and_desist")
        if "penalt" in e:
            acts.append("monetary_penalty")
        if "skilled person" in e:
            acts.append("skilled_person_appointment")
        if "public statement" in e:
            acts.append("public_statement")
        qf = ["amount_not_published_in_listing"] if "monetary_penalty" in acts else []
        if date_counts.get(r["date"], 0) >= 5:
            qf.append(f"batch_publication_date({date_counts[r['date']]}_actions_same_day)")
        o["entity"][i] = str(r["entity"]).strip()
        o["entity_type"][i] = "unlicensed_va_business" if "unlicensed" in cat.lower() else "vasp"
        o["action_date"][i] = pd.to_datetime(r["date"], format="%Y/%m/%d", errors="coerce")
        o["action_type"][i] = ";".join(acts) or "other"
        o["description"][i] = f"{cat}. {det}. Enforcement: {enf}"
        o[LABEL_TEXT][i] = f"{cat}. {det}"
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("VARA", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- FinCEN

_FINCEN_TYPE = {
    "Depository Institutions": "depository_institution",
    "Money Services Businesses": "money_services_business",
    "Casinos": "casino",
    "Securities and Futures": "securities_firm",
    "Precious Metals/Jewelry Industry": "precious_metals_dealer",
}


def _mdy(s: str) -> pd.Timestamp:
    for fmt in ("%m/%d/%Y", "%m-%d-%Y"):
        t = pd.to_datetime(s, format=fmt, errors="coerce")
        if not pd.isna(t):
            return t
    return pd.NaT


def adapt_fincen(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    n = len(df)
    o = _base(n, regulator="FinCEN", jurisdiction="US", country_iso3="USA", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount=None, currency=None, amount_source=None,
              amount_is_aggregate=False, n_entities=1, is_enforcement=True, date_precision="day",
              description_is_thin=True, entity_is_named=True, source_url_kind="document",
              action_type="bsa_enforcement_action")
    for i, r in enumerate(df.to_dict("records")):
        inst = str(r["institution"]).strip()
        sec = r.get("sector")
        sec = None if pd.isna(sec) else str(sec).strip()
        qf = ["amount_in_document_not_extracted"]
        if sec is None:
            types = ["unknown"]
            qf.append("sector_missing_in_source")
        else:
            types = [_FINCEN_TYPE.get(p.strip(), "unknown") for p in sec.split(",")]
        sector = SECTOR_OF_TYPE.get(types[0], "unknown") if len(types) == 1 else "multiple"
        if _VA_NAME.search(inst):
            sector = "virtual_assets"
            qf.append("sector_from_name_heuristic(virtual_assets)")
        o["entity"][i] = inst
        o["entity_type"][i] = ";".join(types)
        o["entity_sector"][i] = sector
        o["action_date"][i] = _mdy(str(r["date"]))
        o["description"][i] = f"FinCEN enforcement action, matter {r['matter_number']}: {inst}" + (
            f" ({sec})" if sec else "")
        o[LABEL_TEXT][i] = ""
        o["source_url"][i] = str(r["document_url"]).strip()
        o["source_url_raw"][i] = str(r["document_url"]).strip()
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("FinCEN", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- Federal Reserve

_NON_ENF_FRB = re.compile(r"^\s*(section 19 letters?|termination|modification|amendment|orders? on interlocutory)",
                          re.I)
# Controlled vocabulary for the Fed's free-text Action field (every distinct phrase in the 2026-12 CSV maps here).
_FRB_ACTIONS: list[tuple[str, str]] = [
    (r"civil money penalty", "monetary_penalty"),
    (r"cease and desist", "cease_and_desist"),
    (r"written agreement", "written_agreement"),
    (r"prohibition", "prohibition"),
    (r"section 19", "section_19_letter"),
    (r"prompt corrective action", "prompt_corrective_action"),
    (r"notice of intent", "notice_of_intent"),
    (r"suspension", "suspension"),
    (r"order to terminate activities", "order_to_terminate_activities"),
    (r"consent order", "consent_order"),
    (r"modification", "modification"),
    (r"interlocutory review", "interlocutory_review"),
]
_FRB_AMOUNT = re.compile(
    r"(?:\$\s*|civil money penalty[\s,]+)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(million|billion)?\b", re.I)


def _fed_amounts(text: str) -> list[float]:
    out = []
    for num, unit in _FRB_AMOUNT.findall(text):
        v = float(num.replace(",", ""))
        out.append(v * {"million": 1e6, "billion": 1e9}.get((unit or "").lower(), 1))
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def adapt_fed(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    df = df.rename(columns=lambda c: c.replace("﻿", "").strip())
    n = len(df)
    o = _base(n, regulator="FRB", jurisdiction="US", country_iso3="USA", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount_is_aggregate=False, n_entities=1,
              date_precision="day", description_is_thin=True, entity_is_named=True)
    for i, r in enumerate(df.to_dict("records")):
        g = {k: (None if pd.isna(v) else str(v).strip()) for k, v in r.items()}
        action = g.get("Action") or ""
        indiv, org = g.get("Individual"), g.get("Banking Organization")
        qf: list[str | None] = []
        if indiv:
            ent, etype, sector = indiv, "individual", "individual"
        else:
            ent, etype, sector = (org or "(unnamed)"), "banking_organization", "banking"
        # Action is free text: "Civil Money Penalty $5,000,000", "Civil Money Penalty, $54.75 million",
        # "Civil Money Penalty 87,500" (no $), "... (collectively with <party>, <city>, <state>) $2,000".
        shared = re.search(r"\(\s*colle\w*ly\b[^)]*\)", action, re.I)
        text = action.replace(shared.group(0), " ") if shared else action
        amounts = _fed_amounts(text)
        amt = None
        if amounts:
            amt = amounts[0]
            if len(amounts) > 1:
                qf.append(f"multiple_amounts_in_action(n={len(amounts)},first_kept)")
        if shared and amt:
            o["amount_is_aggregate"][i] = True
            qf.append("amount_shared_with_other_parties")
        acts = [code for pat, code in _FRB_ACTIONS if re.search(pat, text, re.I)]
        if re.match(r"^\s*amendment", text, re.I):  # an amendment changes an existing order; it is not a new one
            acts = ["amendment"]
        if not acts:
            acts = ["unmapped"]
            qf.append(f"action_type_unmapped({_slug(text)[:40]})")
        acts = list(dict.fromkeys(acts))
        is_enf = not bool(_NON_ENF_FRB.match(text.strip()))
        if not is_enf:
            qf.append("not_an_enforcement_action(section_19_amendment_modification_or_procedural)")
        url = g.get("URL")
        if url and url.upper() == "DNE":  # the Fed CSV's own marker: document does not exist online
            url = None
            qf.append("no_row_url(DNE_in_source)")
        elif url and not re.match(r"^https?://", url):
            url = "https://www.federalreserve.gov/" + url.lstrip("/")
        kind = "document" if (url and url.lower().endswith(".pdf")) else "press_release"
        if not url:
            url, kind = LISTING["FRB"], "listing_page"
            if "no_row_url(DNE_in_source)" not in qf:
                qf.append("no_row_url")
        desc = f"Federal Reserve {action}: {ent}"
        if indiv and g.get("Individual Affiliation"):
            desc += f" (affiliation: {g['Individual Affiliation']})"
        if g.get("Note"):
            desc += f". Note: {re.sub('<[^>]+>', '', g['Note'])}"
        o["entity"][i] = ent
        o["entity_type"][i] = etype
        o["entity_sector"][i] = sector
        o["action_date"][i] = pd.to_datetime(g.get("Effective Date"), format="%Y-%m-%d", errors="coerce")
        o["action_type"][i] = ";".join(acts)
        o["is_enforcement"][i] = is_enf
        o["amount"][i] = amt if (amt and amt > 0) else None
        o["currency"][i] = "USD" if (amt and amt > 0) else None
        o["amount_source"][i] = "action_field" if (amt and amt > 0) else None
        o["amount_kind"][i] = "penalty" if (amt and amt > 0) else None
        o["description"][i] = desc
        o[LABEL_TEXT][i] = action + (" " + g["Note"] if g.get("Note") else "")
        o["source_url"][i] = url
        o["source_url_kind"][i] = kind
        o["source_url_raw"][i] = g.get("URL")
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("FRB", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- OCC

_OCC_TYPE = {"CMP": "monetary_penalty", "C&D": "cease_and_desist", "FA": "formal_agreement",
             "PROHIBITION": "prohibition", "REST": "cease_and_desist;restitution",
             "1829": "prohibition_notification_1829", "NOTICE": "notice_of_charges",
             "PCAD": "prompt_corrective_action", "SEC": "securities_enforcement", "CD": "capital_directive",
             "GLBA": "glba_agreement", "SUSPENSION": "suspension", "SASO": "safety_and_soundness_order"}


_OCC_EXPORT_TO_CELLS = {"Institution": "institution", "CharterNumber": "charter", "Company": "company",
                        "Individual": "individual", "Location": "city_state", "TypeCode": "type",
                        "Type": "type_name", "Amount": "amount", "StartDate": "start_date",
                        "StartDocuments": "start_doc", "TerminationDate": "term_date",
                        "TerminationDocuments": "term_doc", "DocketNumber": "docket",
                        "SubjectMatters": "subject_matters"}
_OCC_MODERN_DOC = re.compile(r"(\d{4}-\d+[A-Z]?|[A-Z]{2,3}-[A-Z]{2,4}-\d{2,4}-\d+[A-Z]?)")


def _occ_link_map() -> dict[str, dict]:
    """start_doc -> {url, amount_text} from the paged HTML scrape (the only place the site exposes doc links)."""
    f = paths.RAW_DIR / "occ_paged_scrape.csv"
    if not f.exists():
        return {}
    links = pd.read_csv(f, dtype=str, keep_default_na=False)
    out: dict[str, dict] = {}
    for r in links.to_dict("records"):
        doc = r.get("start_doc", "").strip()
        if doc and doc not in out:
            out[doc] = {"url": r.get("start_doc_url") or None, "amount_text": r.get("amount", "")}
    return out


def adapt_occ(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    """OCC site CSV export (all records). Document links are joined from the paged scrape where it reached;
    elsewhere the row points at the OCC search page and a pattern-derived PDF link is kept only in
    source_url_raw, flagged unverified (the pattern is right for ~97% of scraped rows, not all)."""
    if "TypeCode" in df.columns:
        df = df.rename(columns=_OCC_EXPORT_TO_CELLS)
    n = len(df)
    links = _occ_link_map()
    o = _base(n, regulator="OCC", jurisdiction="US", country_iso3="USA", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount_is_aggregate=False, n_entities=1,
              date_precision="day", entity_is_named=True, is_enforcement=True)
    for i, r in enumerate(df.to_dict("records")):
        g = {k: (None if pd.isna(v) or str(v).strip() in ("", "N/A") else str(v).strip()) for k, v in r.items()}
        qf: list[str | None] = []
        if g.get("individual"):
            ent, etype, sector = g["individual"], "individual", "individual"
        else:
            ent, etype, sector = (g.get("institution") or g.get("company") or "(unnamed)"), "national_bank_or_fsa", "banking"
            if not g.get("institution") and g.get("company"):
                etype, sector = "bank_service_company_or_affiliate", "banking_services"
        code = (g.get("type") or "").upper()
        act = _OCC_TYPE.get(code, f"occ_type:{code or 'blank'}")
        try:
            amt = float((g.get("amount") or "").replace(",", "").replace("$", "")) if g.get("amount") else None
        except ValueError:
            amt = _parse_money(g.get("amount") or "")
        doc = (g.get("start_doc") or "").split(";")[0].strip()
        hit = links.get(doc) if doc else None
        if hit and hit["amount_text"].lower() == "see order":
            qf.append("amount_see_order_document")
        if hit and hit["url"]:
            url, kind, raw_url = hit["url"], "document", hit["url"]
        else:
            url, kind = LISTING["OCC"], "listing_page"
            raw_url = None
            qf.append("no_row_document")
            if not hit and doc and _OCC_MODERN_DOC.fullmatch(doc):
                raw_url = f"https://occ.gov/static/enforcement-actions/ea{doc}.pdf"
                qf.append("derived_pdf_url_unverified")
        subj = g.get("subject_matters")
        desc = f"OCC {g.get('type_name') or code or 'action'} against {ent}"
        if etype == "individual" and g.get("institution"):
            desc += f" (institution: {g['institution']})"
        if g.get("city_state"):
            desc += f", {g['city_state']}"
        if subj:
            desc += f". Subject matters: {subj}"
        o["entity"][i] = ent
        o["entity_type"][i] = etype
        o["entity_sector"][i] = sector
        o["action_date"][i] = pd.to_datetime(g.get("start_date"), format="%m/%d/%Y", errors="coerce")
        o["action_type"][i] = act
        o["amount"][i] = amt if (amt and amt > 0) else None
        o["currency"][i] = "USD" if (amt and amt > 0) else None
        o["amount_source"][i] = "occ_export" if (amt and amt > 0) else None
        o["amount_kind"][i] = (None if not (amt and amt > 0) else "penalty" if code == "CMP" else
                               "restitution" if code == "REST" else "unspecified")
        o["description"][i] = desc
        o["description_is_thin"][i] = not bool(subj)
        o[LABEL_TEXT][i] = subj or ""
        o["source_url"][i] = url
        o["source_url_kind"][i] = kind
        o["source_url_raw"][i] = raw_url
        o["quality_flags"][i] = _flags(*qf)
        o["event_id"][i] = _event_id("OCC", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- SEC

def adapt_sec(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    n = len(df)
    o = _base(n, regulator="SEC", jurisdiction="US", country_iso3="USA", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount=None, currency=None, amount_source=None,
              amount_is_aggregate=False, n_entities=1, is_enforcement=True, date_precision="day",
              description_is_thin=True, entity_is_named=True, entity_type="securities_party",
              entity_sector="securities_investment", action_type="litigation_release",
              source_url_kind="press_release")
    for i, r in enumerate(df.to_dict("records")):
        resp = str(r.get("respondents") or "").strip() or "(unnamed)"
        url = str(r.get("release_url") or "").strip() or LISTING["SEC"]
        o["entity"][i] = resp
        o["action_date"][i] = pd.to_datetime(str(r.get("date", "")).replace(".", ""), errors="coerce")
        o["description"][i] = f"SEC litigation release {r.get('release_no') or ''}: {resp}".strip()
        o[LABEL_TEXT][i] = ""
        o["source_url"][i] = url
        o["source_url_raw"][i] = r.get("release_url")
        o["quality_flags"][i] = "amount_in_release_not_extracted;not_bank_specific(SEC_parties_are_mostly_non-banks)"
        o["event_id"][i] = _event_id("SEC", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- CFPB

def _cfpb_sector(text: str) -> tuple[str, str]:
    t = text.lower()
    if re.search(r"\bbank\b|\bbank,|n\.a\.|national association|credit union", t):
        return "bank_or_credit_union", "banking"
    if re.search(r"remittance|money transmit|money transfer|payment", t):
        return "nonbank_payments", "money_transfer_fx"
    if re.search(r"crypto|virtual currenc|digital asset", t):
        return "nonbank_va", "virtual_assets"
    if re.search(r"mortgage|loan|lend|finance|credit card|auto|servic", t):
        return "nonbank_lender_or_servicer", "finance_company"
    return "unknown", "unknown"


def adapt_cfpb(df: pd.DataFrame, file: Path, sha: str) -> pd.DataFrame:
    n = len(df)
    o = _base(n, regulator="CFPB", jurisdiction="US", country_iso3="USA", source_file=f"data/raw/{file.name}",
              source_sha256=sha, is_synthetic=False, amount_is_aggregate=False, n_entities=1,
              is_enforcement=True, date_precision="day", entity_is_named=True, description_is_thin=False,
              source_url_kind="press_release")
    for i, r in enumerate(df.to_dict("records")):
        title = str(r.get("title") or "").strip() or "(unnamed)"
        desc = "" if pd.isna(r.get("description")) else str(r.get("description")).strip()
        etype, sector = _cfpb_sector(f"{title} {desc}")
        d = desc.lower()
        act = ("lawsuit" if re.search(r"filed a (?:lawsuit|complaint)|\bsued\b|adversary proceeding", d) else
               "consent_order" if re.search(r"issued an order|consent order|entered an order", d) else
               "enforcement_action")
        m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*(million|billion)?\s+(?:in\s+)?(?:a\s+)?civil money penalt", desc, re.I)
        amt = None
        if m:
            amt = float(m.group(1).replace(",", "")) * {"million": 1e6, "billion": 1e9}.get((m.group(2) or "").lower(), 1)
        o["entity"][i] = title
        o["entity_type"][i] = etype
        o["entity_sector"][i] = sector
        o["action_date"][i] = pd.to_datetime(str(r.get("date") or ""), format="%Y-%m-%d", errors="coerce")
        o["action_type"][i] = f"{act};monetary_penalty" if amt else act
        o["amount"][i] = amt
        o["currency"][i] = "USD" if amt else None
        o["amount_source"][i] = "listing_description" if amt else None
        o["amount_kind"][i] = "penalty" if amt else None
        o["description"][i] = f"CFPB action against {title}. {desc}".strip()
        o[LABEL_TEXT][i] = desc.replace(title, " ")
        o["source_url"][i] = str(r.get("url") or LISTING["CFPB"])
        o["source_url_raw"][i] = r.get("url")
        o["quality_flags"][i] = _flags("sector_from_text_heuristic" if sector != "unknown" else None,
                                       None if amt else "penalty_amount_not_in_listing_preview")
        o["event_id"][i] = _event_id("CFPB", r)
    return pd.DataFrame(o)


# ----------------------------------------------------------------------------- registry + build

ADAPTERS: dict[str, tuple[str, Callable[[pd.DataFrame, Path, str], pd.DataFrame]]] = {
    "cbuae_enforcement": ("CBUAE", adapt_cbuae),
    "dfsa_regulatory_actions": ("DFSA", adapt_dfsa),
    "vara_enforcement": ("VARA", adapt_vara),
    "adgm_fsra_regulatory_actions": ("FSRA", adapt_fsra),
    "fincen_enforcement": ("FinCEN", adapt_fincen),
    "fed_enforcement_actions": ("FRB", adapt_fed),
    "occ_enforcement_actions": ("OCC", adapt_occ),
    "sec_litigation_releases": ("SEC", adapt_sec),
    "cfpb_enforcement_actions": ("CFPB", adapt_cfpb),
}


def _finalise(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {}
    # transfer role (CLAUDE.md §7, L1+L3): UAE rows ground cards and test; they never train a severity tail
    ev["domain_role"] = np.where(ev["regulator"].isin(schema.UAE_REGULATORS), schema.DOMAIN_ROLE_UAE,
                                 schema.DOMAIN_ROLE_TRAIN)
    # weak Basel labels on the published text only
    labs = [weak_label(d, reg) for d, reg in zip(ev[LABEL_TEXT].fillna(""), ev["regulator"])]
    ev["basel_L1_label"] = [c for c, _, _ in labs]
    ev["basel_L1_rule"] = [rid for _, rid, _ in labs]
    ev["basel_L1_candidates"] = [cand or None for _, _, cand in labs]
    ev["basel_L1_label_source"] = [WEAK_LABEL_SOURCE if c else None for c, _, _ in labs]
    ev.loc[~ev["is_enforcement"].fillna(True).astype(bool),
           ["basel_L1_label", "basel_L1_rule", "basel_L1_label_source"]] = None
    multi = ev["basel_L1_candidates"].fillna("").str.contains(";")
    ev.loc[multi, "quality_flags"] = ev.loc[multi, "quality_flags"].fillna("").map(
        lambda s: _flags(s or None, "ambiguous_weak_label"))
    # CBUAE: thin unless the title itself states the conduct
    cb = ev["regulator"] == "CBUAE"
    ev.loc[cb, "description_is_thin"] = ev.loc[cb, "basel_L1_rule"].isna()
    # FinCEN source-rule labels do not make the text less thin
    is_aed = ev["currency"].eq("AED").fillna(False).to_numpy(bool)
    is_usd = ev["currency"].eq("USD").fillna(False).to_numpy(bool)
    amt = ev["amount"].astype("float64").to_numpy()
    ev["amount_usd"] = np.where(is_aed, amt / AED_PER_USD, np.where(is_usd, amt, np.nan))
    ev["amount_usd"] = ev["amount_usd"].round(2)
    # exact duplicates (identical raw record) share an event_id - keep the first
    dups = ev["event_id"].duplicated(keep="first")
    stats["exact_duplicates_dropped"] = ev.loc[dups].groupby("regulator").size().to_dict()
    ev = ev.loc[~dups].copy()
    # near duplicates: same regulator + entity + date + action, different raw record
    key = ev[["regulator", "entity", "action_date", "action_type"]].astype(str).agg("|".join, axis=1)
    near = key.duplicated(keep=False) & ~ev["entity"].str.startswith("(")
    ev.loc[near, "quality_flags"] = ev.loc[near, "quality_flags"].fillna("").map(
        lambda s: _flags(s or None, "possible_duplicate(same_party_date_action)"))
    stats["possible_duplicates_flagged"] = ev.loc[near].groupby("regulator").size().to_dict()
    bad_dates = ev["action_date"].isna()
    if bad_dates.any():
        ev.loc[bad_dates, "quality_flags"] = ev.loc[bad_dates, "quality_flags"].fillna("").map(
            lambda s: _flags(s or None, "unparsed_date"))
    stats["unparsed_dates"] = ev.loc[bad_dates].groupby("regulator").size().to_dict()
    ev = ev.drop(columns=[LABEL_TEXT])
    ev = ev.sort_values(["action_date", "regulator", "event_id"], na_position="last").reset_index(drop=True)
    return ev, stats



# ----------------------------------------------------------------------------- UAE decision documents

# document review flags that stop an amount entering the event table (it stays in uae_documents.parquet + a flag)
_BLOCKING = ("suspended_penalty", "appeal_or_review_decision", "per_entity_amount")
_DFSA_PRIORITY = {"Decision Notice": 0, "Final Notice": 0, "Administrative Fine": 1, "Consent Order": 2,
                  "Enforceable Undertaking": 3}


def _title_key(t) -> str:
    return re.sub(r"[^a-z0-9]", "", str(t).lower())


_US_STALE = ("amount_in_release_not_extracted", "amount_in_document_not_extracted", "penalty_amount_not_in_listing_preview")


def _join_us_amounts(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Civil-penalty amounts read from SEC / FinCEN / CFPB documents (data/processed/us_amounts.parquet,
    `amounts extract`). Fills rows without an amount (amount_source='document'); checks listing amounts; carries a
    document's amount once even if several rows share it; documents with several distinct penalties only get a flag."""
    from . import us_amounts as um

    if not um.OUT.exists():
        return ev, {"us_amounts_table": "absent"}
    doc = um.load_out().drop_duplicates(["regulator", "url"]).set_index(["regulator", "url"])
    ev = ev.copy()
    for c in ("amount", "amount_usd"):
        ev[c] = ev[c].astype("float64")
    added = confirmed = differs = multi = 0
    used: set = set()
    for i in ev.index[ev.regulator.isin(["SEC", "FinCEN", "CFPB"])]:
        key = (ev.at[i, "regulator"], str(ev.at[i, "source_url"]))
        if key not in doc.index:
            continue
        d = doc.loc[key]
        dflags = "" if pd.isna(d["flags"]) else str(d["flags"])
        old_qf = ev.at[i, "quality_flags"]
        qf = [x for x in ("" if pd.isna(old_qf) else str(old_qf)).split(";") if x and not x.startswith(_US_STALE)]
        if pd.notna(d.amount_usd):
            if pd.notna(ev.at[i, "amount"]):
                same = abs(float(ev.at[i, "amount"]) - float(d.amount_usd)) <= 0.005 * float(d.amount_usd)
                qf.append("amount_confirmed_by_document" if same else f"amount_document_differs({d.amount_usd:.0f})")
                confirmed += same
                differs += not same
            elif key in used:
                qf.append("document_amount_not_carried(carried_on_another_row_sharing_this_document)")
            else:
                used.add(key)
                ev.at[i, "amount"] = ev.at[i, "amount_usd"] = float(d.amount_usd)
                ev.at[i, "currency"] = "USD"
                ev.at[i, "amount_source"] = "document"
                ev.at[i, "amount_kind"] = "penalty"
                qf.append("amount_from_document" + (f"({dflags})" if dflags else ""))
                added += 1
        elif "multiple_penalty_amounts" in dflags:
            qf.append(f"document_multiple_penalty_amounts({d.all_penalties})")
            multi += 1
        elif "source_scale_conflict" in dflags:
            qf.append(next(f for f in dflags.split(";") if f.startswith("source_scale_conflict")))
        else:
            qf.append("no_penalty_amount_in_document")
        ev.at[i, "quality_flags"] = _flags(*qf)
    return ev, {"us_amounts_table": "used", "amounts_added": added, "listing_amounts_confirmed": int(confirmed),
                "listing_amounts_differ": int(differs), "multiple_penalties_flagged": multi}


def _apply_resolutions(ev: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """config/data_resolutions.yaml: replace a named conflict flag with its 'resolved' flag (values are not changed
    unless an entry says so; today's entries keep the listed value and only document the decision)."""
    import yaml

    f = paths.CONFIG_DIR / "data_resolutions.yaml"
    if not f.exists():
        return ev, 0
    n = 0
    for r in yaml.safe_load(f.read_text(encoding="utf-8")).get("resolutions", []):
        hit = ev["source_url"] == r["source_url"]
        for i in ev.index[hit]:
            flags = [x for x in ("" if pd.isna(ev.at[i, "quality_flags"]) else str(ev.at[i, "quality_flags"])).split(";") if x]
            new = [r["flag"] if x.endswith(r["conflict"]) else x for x in flags]
            if new != flags:
                ev.at[i, "quality_flags"] = _flags(*new)
                n += 1
    return ev, n


_URL_MATCHED = ("DFSA", "FSRA")     # event rows that link their own notice PDF (matched on source_url)


def _join_documents(ev: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach what the regulators' own documents say (data/processed/uae_documents.parquet, `documents run`).

    - CBUAE: source_url becomes the press release's own PDF (matched on title + date to the card it sits in).
    - Amounts from the operative sentence fill rows that had none (amount_source='document'); review-flagged amounts
      (suspended, appeal, per-entity) are not carried - only a flag is. Title amounts are checked against the PDF.
    - Rows with readable decision text get `document_text_available(...)`; the text is in the documents table.
    Weak labels are NOT recomputed from document text (rules were built for titles; see data card).
    """
    from . import documents as dmod

    stats = {"documents_table": "absent"}
    if not dmod.OUT.exists():
        return ev, stats
    doc = pd.read_parquet(dmod.OUT, columns=["regulator", "date", "title", "category", "source_url", "downloaded",
                                             "n_chars", "text_method", "amount", "currency", "rule", "review_flags"])
    doc = doc[doc.downloaded]
    ev = ev.copy()
    for c in ("amount", "amount_usd"):
        ev[c] = ev[c].astype("float64")
    n_amt = n_conf = n_text = n_url = 0
    # CBUAE: map each event row to its own press-release PDF via title + date
    cb_doc = doc[doc.regulator == "CBUAE"].copy()
    cb_doc["key"] = cb_doc.title.map(_title_key) + "|" + pd.to_datetime(
        cb_doc.date.str.strip(), format="%d %B %Y", errors="coerce").dt.date.astype(str)
    cb_doc = cb_doc.drop_duplicates("key").set_index("key")
    url_doc = doc[doc.regulator.isin(_URL_MATCHED)].drop_duplicates("source_url").set_index("source_url")
    # an amount documented twice (same party + amount) is carried once, on the highest-priority document type
    dfsa_dup_loser = set()
    d = doc[doc.regulator.isin(_URL_MATCHED) & doc.review_flags.str.contains("same_action_other_document")]
    for _, g in d.groupby([d.regulator, d.amount]):
        g = g.assign(p=g.category.map(_DFSA_PRIORITY).fillna(9)).sort_values("p")
        dfsa_dup_loser |= set(g.source_url.iloc[1:])
    # several event rows can point at one document (an undertaking later restated in a decision notice): the amount
    # is carried once, on the row whose action type matches the document best
    _act_rank = {"decision_notice": 0, "final_notice": 0, "monetary_penalty": 1, "consent_order": 2,
                 "enforceable_undertaking": 3}
    rows = ev.index[ev.regulator.isin(["CBUAE", *_URL_MATCHED])]
    rows = sorted(rows, key=lambda j: (str(ev.at[j, "source_url"]), _act_rank.get(str(ev.at[j, "action_type"]), 9),
                                       str(ev.at[j, "action_date"])))
    amount_used: set[str] = set()
    for i in rows:
        r = ev.loc[i]
        if r.regulator == "CBUAE":
            key = _title_key(r.description) + "|" + str(pd.Timestamp(r.action_date).date() if pd.notna(r.action_date) else "")
            if key not in cb_doc.index:
                continue
            dr = cb_doc.loc[key]
            dr_url = dr.source_url
            ev.at[i, "source_url"] = dr.source_url
            ev.at[i, "source_url_kind"] = "press_release"
            ev.at[i, "source_url_flag"] = None
            n_url += 1
        else:
            if r.source_url not in url_doc.index:
                continue
            dr = url_doc.loc[r.source_url]
            dr_url = r.source_url
        qf = [x for x in ("" if pd.isna(r.quality_flags) else str(r.quality_flags)).split(";") if x and not x.startswith(
            ("amount_not_in_title(press_release_pdf_not_parsed)", "conduct_not_in_listing(decision_notice_pdf_not_parsed)",
             "amount_in_document_not_extracted"))]
        if dr.n_chars >= dmod.MIN_TEXT_CHARS and "garbled_text_layer" not in dr.review_flags:
            qf.append(f"document_text_available({dr.text_method})")
            n_text += 1
        flags = [f for f in ("" if pd.isna(dr.review_flags) else str(dr.review_flags)).split(";") if f]
        if pd.notna(dr.amount):
            blocked = [f for f in flags if f.startswith(_BLOCKING)] or (
                ["same_action_other_document"] if dr.name in dfsa_dup_loser else [])
            if pd.notna(r.amount):
                same = abs(float(r.amount) - float(dr.amount)) <= 0.005 * float(dr.amount)
                qf.append("amount_confirmed_by_document" if same else f"amount_document_differs({dr.amount:.0f})")
                n_conf += same
            elif blocked:
                qf.append(f"document_amount_not_carried({dr.amount:.0f} {dr.currency}: {','.join(blocked)})")
            elif dr_url in amount_used:
                qf.append(f"document_amount_not_carried({dr.amount:.0f} {dr.currency}: carried_on_another_row_sharing_this_document)")
            else:
                amount_used.add(dr_url)
                ev.at[i, "amount"] = float(dr.amount)
                ev.at[i, "currency"] = dr.currency
                ev.at[i, "amount_source"] = "document"
                ev.at[i, "amount_kind"] = "penalty"
                ev.at[i, "amount_usd"] = round(float(dr.amount) / (AED_PER_USD if dr.currency == "AED" else 1.0), 2)
                ev.at[i, "amount_is_aggregate"] = bool((r.n_entities or 1) > 1 or "multiple_entities_total" in flags)
                n_amt += 1
        qf += [f"document_{f}" for f in flags if f.startswith(("date_conflict", "ocr_text", "multiple_entities"))]
        ev.at[i, "quality_flags"] = _flags(*qf)
    stats = {"documents_table": "used", "amounts_added_from_documents": n_amt, "title_amounts_confirmed": int(n_conf),
             "rows_with_document_text": n_text, "cbuae_urls_verified": n_url}
    return ev, stats


def build(write: bool = True) -> tuple[pd.DataFrame, dict]:
    frames, inputs = [], {}
    for name, (reg, fn) in ADAPTERS.items():
        f = paths.RAW_DIR / f"{name}.csv"
        if not f.exists():
            inputs[name] = {"status": "absent"}
            log.info("build: %s absent - skipped", f.name)
            continue
        raw = pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=True)
        sha = sha256_file(f)
        part = fn(raw, f, sha)
        lt = part.pop(LABEL_TEXT).astype("string")
        part = schema.coerce(part)
        part[LABEL_TEXT] = lt.values
        frames.append(part)
        inputs[name] = {"status": "used", "regulator": reg, "rows_in": int(len(raw)), "sha256": sha}
        log.info("build: %-28s %5d rows -> %s", f.name, len(raw), reg)
    if not frames:
        raise FileNotFoundError(f"No raw files in {paths.RAW_DIR}. Run `python -m scenariosense import-raw` first.")
    ev = pd.concat(frames, ignore_index=True)
    ev, stats = _finalise(ev)
    ev, stats["documents"] = _join_documents(ev)
    ev, stats["us_document_amounts"] = _join_us_amounts(ev)
    ev, stats["resolutions_applied"] = _apply_resolutions(ev)
    ev = schema.coerce(ev)
    schema.validate(ev)
    manifest = {
        "build_version": BUILD_VERSION,
        "weak_label_version": WEAK_LABEL_SOURCE,
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "rows": int(len(ev)),
        "rows_by_regulator": ev.groupby("regulator").size().to_dict(),
        "inputs": inputs,
        **stats,
        "aed_per_usd": AED_PER_USD,
    }
    if write:
        paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        ev.to_parquet(paths.EVENTS_PARQUET, index=False)
        ev.to_csv(paths.PROCESSED_DIR / "events.csv", index=False, encoding="utf-8")
        manifest["events_sha256"] = sha256_file(paths.EVENTS_PARQUET)
        paths.BUILD_MANIFEST.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        log.info("build: wrote %s (%d rows)", paths.EVENTS_PARQUET, len(ev))
    return ev, manifest


def load_events() -> pd.DataFrame:
    if not paths.EVENTS_PARQUET.exists():
        raise FileNotFoundError("data/processed/events.parquet missing - run `python -m scenariosense build-events`")
    return pd.read_parquet(paths.EVENTS_PARQUET)
