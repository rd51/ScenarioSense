"""Basel II Level-1 operational-risk event types, P-COLD label mappings, and the WEAK keyword labeller.

The weak labeller is a starting point for annotation, never a gold label. Every label it emits is
tagged `basel_L1_label_source = "weak_keyword_v1"` together with the rule that fired, so it can be
audited and never confused with gold labels (CLAUDE.md §2: evidence over AI-generated confidence).
Rows whose text does not state the conduct (e.g. "CBUAE imposes a financial sanction on a bank")
stay unlabelled: guessing would fabricate labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Basel II Annex 9 Level-1 event types (BCBS 2006). Codes are ours; names are Basel's.
BASEL_L1: dict[str, str] = {
    "IF": "Internal Fraud",
    "EF": "External Fraud",
    "EPWS": "Employment Practices and Workplace Safety",
    "CPBP": "Clients, Products & Business Practices",
    "DPA": "Damage to Physical Assets",
    "BDSF": "Business Disruption and System Failures",
    "EDPM": "Execution, Delivery & Process Management",
}

# P-COLD (Zhu, Chang & Li 2024) Chinese labels -> Basel codes / English names.
PCOLD_LOSSTYPE_TO_BASEL: dict[str, str] = {
    "内部欺诈": "IF",
    "外部欺诈": "EF",
    "就业制度和公共场所安全事件": "EPWS",
    "客户、产品和业务活动事件": "CPBP",
    "实物资产的损坏": "DPA",
    "信息科技系统事件": "BDSF",
    "执行、交割和流程管理事件": "EDPM",
}
PCOLD_CAUSE_TO_EN: dict[str, str] = {
    "人员": "People",
    "流程": "Process",
    "系统": "Systems",
    "外部事件": "External events",
}
# Basel business lines (Annex 8) as used by P-COLD; "其他" = other / unassigned.
PCOLD_BUSINESS_TO_EN: dict[str, str] = {
    "公司金融": "Corporate Finance",
    "交易和销售": "Trading and Sales",
    "零售银行": "Retail Banking",
    "商业银行": "Commercial Banking",
    "支付和结算": "Payment and Settlement",
    "代理服务": "Agency Services",
    "资产管理": "Asset Management",
    "零售经纪": "Retail Brokerage",
    "其他": "Other",
}


@dataclass(frozen=True)
class Rule:
    code: str
    name: str
    pattern: re.Pattern


def _r(code: str, name: str, pattern: str) -> Rule:
    return Rule(code, name, re.compile(pattern, re.IGNORECASE))


# Ordered: the first matching rule wins; all matches are recorded as candidates.
# Word boundaries are deliberate (the v0 rules matched "fire" in "fired", "labour" in "laboratory").
WEAK_RULES_V1: tuple[Rule, ...] = (
    _r("IF", "if_embezzlement", r"\bembezzl\w*|\bmisappropriat\w*|\bemployee theft\b|\bself[- ]dealing\b"
       r"|\bunauthori[sz]ed trading\b|\brogue trad\w*"),
    _r("EF", "ef_external_fraud", r"\bphishing\b|\bhack(?:ed|ing|er|ers)?\b|\bcyber[- ]?attack\w*|\bforg(?:ed|ery|eries)\b"
       r"|\bcounterfeit\w*|\bidentity theft\b|\b(?:cheque|check) fraud\b"),
    _r("CPBP", "cpbp_aml_sanctions", r"\bmoney laundering\b|\banti[- ]money\b|\bAML\b|\bCFT\b|\bbank secrecy act\b"
       r"|\bBSA\b|\bterrorist financing\b|\bKYC\b|\bknow[- ]your[- ]customer\b|\bsanctions (?:screening|compliance|evasion)\b"
       r"|\bOFAC\b"),
    _r("CPBP", "cpbp_unlicensed_activity", r"\bunlicen[sc]ed\b|\bwithout (?:a )?licen[sc]e\b"),
    _r("CPBP", "cpbp_market_conduct", r"\bmarket manipulation\b|\bmis-?sell\w*|\bconsumer protection\b|\bunfair\b"
       r"|\bdeceptive\b|\bUDAAP\b|\bfiduciary\b|\badvertising\b|\bmarketing\b|\bmisleading\b"),
    _r("EDPM", "edpm_reporting", r"\bCRS\b|\bFATCA\b|\breporting (?:failure|obligation|requirement)s?\b"
       r"|\brecord[- ]?keeping\b|\bfailed to (?:file|report)\b|\bsettlement fail\w*|\bprocessing error\w*"),
    _r("BDSF", "bdsf_system_failure", r"\boutage\w*|\bsystem (?:failure|malfunction|disruption)s?\b|\bdowntime\b"
       r"|\bIT failure\b|\bbusiness disruption\b"),
    _r("DPA", "dpa_physical_damage", r"\bfire\b|\bflood(?:s|ing)?\b|\bearthquake\w*|\bterroris[mt] attack\w*"
       r"|\bnatural disaster\w*|\bvandalism\b"),
    _r("EPWS", "epws_employment", r"\bdiscriminat\w*|\bharass\w*|\bwrongful (?:dismissal|termination)\b"
       r"|\bworkplace safety\b"),
)

# Source-level rule: FinCEN administers the Bank Secrecy Act, so every FinCEN enforcement action is a
# BSA/AML compliance action. Recorded as its own rule id so it can be switched off in sensitivity runs.
SOURCE_RULES_V1: dict[str, tuple[str, str]] = {
    "FinCEN": ("CPBP", "source_fincen_bsa_aml"),
}

WEAK_LABEL_SOURCE = "weak_keyword_v1"


def weak_label(text: str, regulator: str | None = None) -> tuple[str | None, str | None, str]:
    """Return (code, rule_id, candidates) - candidates is a ';'-joined list of every code that matched."""
    t = text or ""
    hits = [(r.code, r.name) for r in WEAK_RULES_V1 if r.pattern.search(t)]
    candidates = ";".join(dict.fromkeys(c for c, _ in hits))
    if hits:
        return hits[0][0], hits[0][1], candidates
    if regulator in SOURCE_RULES_V1:
        code, rid = SOURCE_RULES_V1[regulator]
        return code, rid, code
    return None, None, ""
