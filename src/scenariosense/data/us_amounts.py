"""US penalty amounts from the regulators' own documents: SEC litigation releases, FinCEN orders, CFPB action pages.
Rules are fixed in config/us_amounts.yaml (written before any extraction).

    python -m scenariosense amounts fetch fincen cfpb     generic User-Agent, 2 s apart
    python -m scenariosense amounts fetch sec             SEC fair-access User-Agent (your name + email): run it yourself
    python -m scenariosense amounts extract               -> data/processed/us_amounts.parquet + hand-check sheet

Pages and PDFs are cached in data/raw/documents/<REG>/ and never re-fetched. A 401/403/429 stops the fetch: a block
is never worked around.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from bs4 import BeautifulSoup

from .. import paths
from ..logging_utils import get_logger
from .documents import DOC_DIR, document_text

log = get_logger("data.us_amounts")

SPEC = paths.CONFIG_DIR / "us_amounts.yaml"
OUT = paths.PROCESSED_DIR / "us_amounts.parquet"
HANDCHECK = paths.ROOT / "reports" / "us_amounts_handcheck.md"
GENERIC_UA = "ScenarioSense-UAE/0.1 (academic research prototype; non-commercial)"

_AMT = r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s*(million|billion))?"
_PEN = r"civil\s+(?:money\s+|monetary\s+)?penalt(?:y|ies)|(?:money|monetary)\s+penalt(?:y|ies)"
_P1 = re.compile(rf"(?:{_PEN})[^.$]{{0,80}}?(?:of|in the amount of|totaling|totalling|amounting to|in the sum of)\s+{_AMT}",
                 re.I)
_P2 = re.compile(rf"{_AMT}\s+(?:in\s+)?(?:a\s+|an\s+|total\s+)?(?:{_PEN})", re.I)
_OTHER = re.compile(rf"(disgorgement|restitution|redress|prejudgment interest|consumer relief)[^.$]{{0,40}}?{_AMT}|"
                    rf"{_AMT}\s+(?:in\s+)?(disgorgement|restitution|redress|consumer relief)", re.I)
_EXCLUDE = re.compile(r"up to|maximum|not to exceed|per day|per violation|credit|suspend|waive|offset|\bwould\b", re.I)
_SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
# post-hoc v1.1 (14 Dec 2026, after the hand-check found FinCEN/U.S. Bank: OCC's $75M taken, FinCEN's own $185M missed):
# the regulator's own determination wins; a figure the words just before attribute to ANOTHER agency is excluded.
_OWN = re.compile(rf"(?:penalty in this matter (?:will be|is|of)|determined that the (?:appropriate )?penalty in this "
                  rf"matter is|is imposing a civil money penalty of|determined to impose a civil money penalty of|"
                  rf"determined that a civil money penalty in the amount of|hereby imposes a (?:civil money )?penalty "
                  rf"in the amount of)\s+{_AMT}",
                  re.I)
_OTHER_AGENCY = re.compile(r"\b(?:the OCC|OCC|FDIC|Federal Reserve|Board of Governors|the SEC|U\.S\. Attorney|"
                           r"Department of Justice|DOJ|FINRA|state regulators?)\b[^.$]{0,40}$", re.I)


def load_spec() -> dict:
    return yaml.safe_load(SPEC.read_text(encoding="utf-8"))


def _value(num: str, scale: str | None) -> float:
    return round(float(num.replace(",", "")) * {"million": 1e6, "billion": 1e9}.get((scale or "").lower(), 1.0), 2)


def extract_penalty(text: str) -> dict:
    """{'amount', 'all_penalties', 'other_amounts', 'sentence', 'flags'} under the rules in config/us_amounts.yaml."""
    text = re.sub(r"\s+", " ", text or "")
    floor = load_spec()["amount_rule"]["min_plausible_usd"]
    found: list[tuple[float, str]] = []
    other: list[float] = []
    # "$950,000 million" (CFPB Climb Credit page): a full figure AND a scale word cannot both be right - withhold, flag
    scale_conflict = [m.group(0) for m in re.finditer(r"\$\s?\d{1,3}(?:,\d{3})+\s*(?:million|billion)\b", text, re.I)
                      if re.search(r"(?i)penalt", text[m.end():m.end() + 60] + text[max(0, m.start() - 60):m.start()])]
    for sent in _SENT.split(text):
        for pat in (_P1, _P2):
            for m in pat.finditer(sent):
                start = m.start(1) if pat is _P2 else sent.rfind("$", 0, m.end())
                if _EXCLUDE.search(sent[max(0, start - 60):start]) or _OTHER_AGENCY.search(sent[max(0, start - 60):start]):
                    continue
                v = _value(m.group(1), m.group(2))
                if v >= floor:
                    found.append((v, sent.strip()))
        for m in _OTHER.finditer(sent):
            num, scale = (m.group(2), m.group(3)) if m.group(2) else (m.group(4), m.group(5))
            other.append(_value(num, scale))
    own = [(_value(m.group(1), m.group(2)), sent.strip()) for sent in _SENT.split(text) for m in _OWN.finditer(sent)
           if not _EXCLUDE.search(sent[max(0, m.start(1) - 60):m.start(1)])]
    if own:
        found = [x for x in found if x[0] == own[0][0]] or [own[0]]
    distinct = sorted({v for v, _ in found})
    out = {"amount": None, "all_penalties": distinct, "other_amounts": sorted(set(other)), "sentence": None,
           "flags": []}
    if own:
        out["flags"].append("own_determination")
    if len(distinct) == 1:
        out["amount"] = distinct[0]
    elif len(distinct) > 1 and abs(distinct[-1] - sum(distinct[:-1])) < 0.5:
        out["amount"] = distinct[-1]
        out["flags"].append("total_of_components")
    elif len(distinct) > 1:
        out["flags"].append("multiple_penalty_amounts")
    if scale_conflict:
        out["amount"] = None
        out["flags"].append("source_scale_conflict(" + "|".join(scale_conflict) + ")")
    if out["amount"] is not None:
        out["sentence"] = next((s for v, s in own if v == out["amount"]), None) or \
            next(s for v, s in found if v == out["amount"])
        out["sentence"] = out["sentence"][:600]
    return out


# ----------------------------------------------------------------------------- fetch


def doc_path(regulator: str, url: str, kind: str) -> Path:
    return DOC_DIR / regulator / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.{kind}"


def _ua(kind: str) -> str:
    if kind == "sec_fair_access":
        from .collectors import sec_user_agent

        return sec_user_agent()
    return GENERIC_UA


def fetch(regulator: str, limit: int | None = None, session=None, sleep: Callable = time.sleep) -> dict:
    src = load_spec()["sources"][regulator]
    urls = pd.read_csv(paths.ROOT / src["index"], dtype=str)[src["url_column"]].dropna().str.strip()
    urls = [u for u in dict.fromkeys(urls) if u.startswith("http")]
    todo = [u for u in urls if not doc_path(regulator, u, src["kind"]).exists()]
    if limit is not None:
        todo = todo[:limit]
    s = session or requests.Session()
    s.headers.update({"User-Agent": _ua(src["user_agent"])})
    (DOC_DIR / regulator).mkdir(parents=True, exist_ok=True)
    idx_f = DOC_DIR / regulator / "_index.csv"
    idx = pd.read_csv(idx_f) if idx_f.exists() else pd.DataFrame(columns=["url", "file", "http_status", "bytes",
                                                                              "sha256", "fetched_at"])
    # provenance for pages cached by an interrupted run (the index is saved every 25 pages): hash them now
    have = set(idx["url"]) if len(idx) else set()
    back = []
    for u in urls:
        f = doc_path(regulator, u, src["kind"])
        if u not in have and f.exists():
            data = f.read_bytes()
            back.append({"url": u, "file": f.name, "http_status": "200-backfilled", "bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest(),
                         "fetched_at": dt.datetime.fromtimestamp(f.stat().st_mtime, dt.timezone.utc)
                         .isoformat(timespec="seconds")})
    if back:
        idx = pd.concat([idx, pd.DataFrame(back)], ignore_index=True)
        idx.to_csv(idx_f, index=False)
    got = failed = 0
    for k, url in enumerate(todo):
        if k:
            sleep(src["min_interval_s"])
        f = doc_path(regulator, url, src["kind"])
        rec = {"url": url, "file": f.name, "http_status": None, "bytes": 0, "sha256": None,
               "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        try:
            r = s.get(url, timeout=90)
            rec["http_status"] = r.status_code
            if r.status_code in (401, 403, 429):
                idx = pd.concat([idx[idx.url != url], pd.DataFrame([rec])], ignore_index=True)
                idx.to_csv(idx_f, index=False)
                raise RuntimeError(f"{regulator}: HTTP {r.status_code} at {url} - stopped, not worked around")
            ok = r.status_code == 200 and (src["kind"] != "pdf" or r.content[:4] == b"%PDF")
            if ok:
                tmp = f.with_name(f.name + ".part")                 # atomic: an interrupted run leaves no half page
                tmp.write_bytes(r.content)
                tmp.replace(f)
                rec.update(bytes=len(r.content), sha256=hashlib.sha256(r.content).hexdigest())
                got += 1
            else:
                rec["http_status"] = f"{r.status_code}-unexpected-content" if r.status_code == 200 else r.status_code
                failed += 1
        except requests.RequestException as e:
            rec["http_status"] = f"error: {type(e).__name__}"
            failed += 1
        idx = pd.concat([idx[idx.url != url], pd.DataFrame([rec])], ignore_index=True)
        if k % 25 == 0 or k == len(todo) - 1:
            idx.to_csv(idx_f, index=False)
    idx.to_csv(idx_f, index=False)
    return {"regulator": regulator, "urls": len(urls), "fetched": got, "failed": failed,
            "cached_before": len(urls) - len(todo) if limit is None else None,
            "still_missing": sum(not doc_path(regulator, u, src["kind"]).exists() for u in urls)}


# ----------------------------------------------------------------------------- text + extract


def html_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for t in soup(["script", "style", "nav", "header", "footer", "aside"]):
        t.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    return main.get_text(" ", strip=True)


def extract(regulators=("FinCEN", "CFPB", "SEC")) -> dict:
    spec = load_spec()["sources"]
    rows = []
    for reg in regulators:
        src = spec[reg]
        urls = pd.read_csv(paths.ROOT / src["index"], dtype=str)[src["url_column"]].dropna().str.strip()
        for url in dict.fromkeys(urls):
            f = doc_path(reg, url, src["kind"])
            if not f.exists():
                continue
            if src["kind"] == "pdf":
                text, _, method = document_text(f, reg)
            else:
                text, method = html_text(f), "html"
            r = extract_penalty(text)
            rows.append({"regulator": reg, "url": url, "file": f.name, "text_method": method,
                         "text_chars": len(text), "amount_usd": r["amount"],
                         "all_penalties": ";".join(f"{v:.2f}" for v in r["all_penalties"]),
                         "other_amounts": ";".join(f"{v:.2f}" for v in r["other_amounts"]),
                         "sentence": r["sentence"], "flags": ";".join(r["flags"])})
    df = pd.DataFrame(rows, columns=["regulator", "url", "file", "text_method", "text_chars", "amount_usd",
                                     "all_penalties", "other_amounts", "sentence", "flags"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    summary = (df.assign(has=df.amount_usd.notna(), multi=df["flags"].str.contains("multiple"))
               .groupby("regulator").agg(documents=("url", "size"), with_amount=("has", "sum"),
                                         multiple_flagged=("multi", "sum")).to_dict("index"))
    return {"file": str(OUT.relative_to(paths.ROOT)), "by_regulator": summary,
            "handcheck": write_handcheck(df)}


def load_out() -> pd.DataFrame:
    return pd.read_parquet(OUT)


def write_handcheck(df: pd.DataFrame, n: int = 20) -> str:
    rng = np.random.default_rng(42)
    lines = ["# US penalty amounts - hand-check sheet", "",
             "For each row a person reads the sentence and marks **ok** if the amount is the civil penalty this "
             "action imposes, else **wrong** with the reason. Precision per regulator is reported (config/us_amounts.yaml).", ""]
    for reg, g in df[df.amount_usd.notna()].groupby("regulator"):
        pick = g.iloc[sorted(rng.choice(len(g), size=min(n, len(g)), replace=False))]
        lines += [f"## {reg} ({len(pick)} of {len(g)})", "", "| # | amount (USD) | sentence | verdict |", "|---|---|---|---|"]
        for k, (_, r) in enumerate(pick.iterrows(), 1):
            sent = str(r.sentence).replace("|", "/")
            lines.append(f"| {k} | {r.amount_usd:,.0f} | {sent} ([source]({r.url})) | |")
        lines.append("")
    HANDCHECK.parent.mkdir(parents=True, exist_ok=True)
    HANDCHECK.write_text("\n".join(lines), encoding="utf-8")
    return str(HANDCHECK.relative_to(paths.ROOT))
