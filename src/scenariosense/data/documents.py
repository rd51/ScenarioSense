"""UAE decision-document pass: regulators' own documents -> conduct text + imposed amounts.

    python -m scenariosense documents index            # re-index CBUAE press releases (title, date, own PDF link)
    python -m scenariosense documents pilot            # the pre-registered 20-document DFSA go/no-go
    python -m scenariosense documents run [--regulator DFSA CBUAE]   # all documents -> uae_documents.parquet

Rules (config/document_pass.yaml, written before the pilot ran): the imposed amount is taken only from the
operative sentence and stored with that sentence as evidence; penalty-calculation steps are ignored; a
'would have imposed' figure is kept separately as the pre-discount amount. Documents are cached as downloaded in
data/raw/documents/<regulator>/ (index in _index.csv) and never re-fetched unless --refresh.
UAE events stay test-only (CLAUDE.md §7, L3): these amounts are outcomes for evaluation, never training data.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
import yaml
from bs4 import BeautifulSoup

from .. import paths
from ..logging_utils import get_logger
from .collectors import CollectorBlocked, _session
from .raw_import import register_raw

log = get_logger("data.documents")

SPEC_YAML = paths.CONFIG_DIR / "document_pass.yaml"
DOC_DIR = paths.RAW_DIR / "documents"
CBUAE_INDEX = paths.RAW_DIR / "cbuae_press_releases.csv"
OUT = paths.PROCESSED_DIR / "uae_documents.parquet"
PILOT_JSON = paths.PROCESSED_DIR / "document_pilot.json"
TEXT_CACHE = paths.PROCESSED_DIR / "document_text"   # derived text (PDF layer or OCR), one .txt per document
MIN_TEXT_CHARS = 500                                  # below this a PDF is treated as a scan and OCR'd

_NUM = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)(?:\s*(million|mn|m|billion|bn)\b)?"
_CUR = r"(USD\$?|US\$|AED|Dhs?\.?|Dirhams?)"
_MULT = {"million": 1e6, "mn": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9}
# operative sentences, most specific first; each pattern must capture currency, number and an optional multiplier
_OPERATIVE = [
    ("impose_penalty", rf"(?:decided to|has decided to|hereby|to)\s+impose[sd]?\b[^.]{{0,220}}?(?:financial penalty|fine|financial sanction)\b[^.]{{0,40}}?{_CUR}\s?{_NUM}"),
    ("imposes_penalty", rf"\bimpos(?:es|ed|ing)\b[^.]{{0,160}}?(?:financial penalty|fine|financial sanction|monetary penalty)\b[^.]{{0,40}}?{_CUR}\s?{_NUM}"),
    ("penalty_of", rf"(?:financial penalty|financial sanction|monetary penalty|administrative fine|fine)\s+(?:amounting to|in the amount of|of)\s+{_CUR}\s?{_NUM}"),
    ("agreed_to_pay", rf"agreed to (?:pay|make a payment)\b[^.]{{0,160}}?{_CUR}\s?{_NUM}"),
    # added 14 Dec 2026 AFTER the pilot (post-hoc fix, seen in a 2008 Enforceable Undertaking); not used for the go/no-go
    ("undertakes_to_pay", rf"undertak(?:es|en|ing) to pay\b[^.]{{0,120}}?{_CUR}\s?{_NUM}"),
]
# CBUAE press releases since 2025 print the new dirham symbol, which the PDF text layer drops: the amount appears with
# no currency ("imposed a financial sanction of 10,700,000"). Added 14 Dec 2026 AFTER the pilot (post-hoc); CBUAE only;
# the currency (AED) is the CBUAE's own title's; validated by the spec's title-amount check.
_BARE = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\s*(?:million|billion))"
_CBUAE_BARE = rf"\bimpos(?:es|ed)\b[^.]{{0,120}}?(?:financial (?:sanctions?|penalty|penalties)|fines?)\b[^.\d]{{0,60}}?(?:of|amounting to|amount)\s+(?:amount\s+)?{_BARE}"
# ADGM FSRA notices (added 14 Dec 2026 AFTER the FSRA pass first ran - post-hoc, FSRA only, every amount hand-checked):
# they say plain "penalty" ("decided to impose a penalty of AED 24,000") and write bare "$5,000".
_FSRA_CUR = r"(USD\$?|US\$|\$|AED)"
_FSRA_RULES = [
    ("fsra_impose_penalty", rf"(?:decided to:?|hereby)\s+(?:[a-z]\.\s+)?impose\b[^.]{{0,160}}?\b(?:financial\s+)?penalt(?:y|ies)\b[^.]{{0,40}}?{_FSRA_CUR}\s?{_NUM}"),
    ("fsra_impose_on", rf"\bimpose on\b[^$]{{0,120}}?\ba financial penalty of\s+{_FSRA_CUR}\s?{_NUM}"),
    ("fsra_total_penalty", rf"\btotal penalt(?:y|ies)(?:/administrative fees)? imposed by the FSRA on\b[^.]{{0,60}}?\bis\s+{_FSRA_CUR}\s?{_NUM}"),
]
# FSRA-only vetoes (post-hoc, 14 Dec 2026 hand-check): a dated narrative of an EARLIER action, or a statutory schedule
_FSRA_VETO = re.compile(r"\bon \d{1,2} \w+ \d{4},? the (?:regulator|fsra) imposed|shall apply for every|up to a maximum", re.I)
_FSRA_EACH = re.compile(rf"penalty of\s+{_FSRA_CUR}\s?{_NUM}", re.I)
_PRE_DISCOUNT = rf"would have imposed\b[^.]{{0,80}}?{_CUR}\s?{_NUM}"


def load_spec() -> dict:
    return yaml.safe_load(SPEC_YAML.read_text(encoding="utf-8"))


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace(" ", " ")).strip()


def _currency(c: str) -> str:
    c = c.upper().rstrip(".")
    return "USD" if c.startswith("US") or c == "$" else "AED"


def _value(num: str, mult: str | None) -> float:
    v = float(num.replace(",", ""))
    return v * _MULT.get((mult or "").lower(), 1.0)


def _sentence(text: str, start: int, end: int) -> str:
    a = max(text.rfind(". ", 0, start) + 2, start - 300, 0)
    b = text.find(". ", end)
    return text[a:(b + 1 if b != -1 and b - end < 300 else end + 120)].strip()


# a match inside one of these contexts is a counterfactual or a calculation step, never the imposed amount
# (found by the 14 Dec hand-check: 'would have imposed', 'considers that a fine of X appropriately reflects', 'Step 2')
_NOT_OPERATIVE = re.compile(r"would (?:otherwise )?have (?:imposed|been)|appropriately reflect|after step|step \d|"
                            r"fine figure|starting point|would be appropriate", re.I)
# OCR reads 0 as o/O and 1 as l/I inside numbers ('50,0o0'); fixed only between digits/commas
_OCR_DIGITS = re.compile(r"(?<=[\d,])[oOlI](?=[\d,])|(?<=\d)[oO](?=[\d,])")


def _ocr_fix(t: str) -> str:
    t = re.sub(r"\bUS0\$", "USD$", t)          # 'US0$5000' (2008 undertaking text layer)
    prev = None
    while prev != t:
        prev, t = t, _OCR_DIGITS.sub(lambda m: "0" if m.group(0) in "oO" else "1", t)
    return t


def extract_amount(text: str, regulator: str | None = None) -> dict:
    """Imposed amount from the operative sentence: the first match in document order, among all rules, that is not
    in a counterfactual or calculation-step sentence."""
    t = _ocr_fix(_norm(text))
    best = None
    for rule, pat in _OPERATIVE:
        for m in re.finditer(pat, t, flags=re.I):
            if _NOT_OPERATIVE.search(_sentence(t, m.start(), m.end())):
                continue
            if regulator == "FSRA" and _FSRA_VETO.search(_sentence(t, m.start(), m.end())):
                continue
            if best is None or m.start() < best[1].start():
                best = (rule, m)
            break
    out = {"amount": None, "currency": None, "pre_discount_amount": None, "evidence": None, "rule": None}
    if best:
        rule, m = best
        cur, num, mult = m.group(1), m.group(2), m.group(3)
        out.update(amount=_value(num, mult), currency=_currency(cur), rule=rule,
                   evidence=_sentence(t, m.start(), m.end()))
    if best is None and regulator == "CBUAE":
        m = next((m for m in re.finditer(_CBUAE_BARE, t, flags=re.I)
                  if not _NOT_OPERATIVE.search(_sentence(t, m.start(), m.end()))), None)
        if m:
            num = m.group(1).lower()
            mult = next((w for w in ("billion", "million") if w in num), None)
            out.update(amount=_value(num.replace(mult or "", "").strip(), mult), currency="AED", rule="cbuae_bare_amount",
                       evidence=_sentence(t, m.start(), m.end()))
    if best is None and regulator == "FSRA":
        hits = []
        for rule, pat in _FSRA_RULES:
            m = next((m for m in re.finditer(pat, t, flags=re.I)
                      if not _NOT_OPERATIVE.search(_sentence(t, m.start(), m.end()))
                      and not _FSRA_VETO.search(_sentence(t, m.start(), m.end()))), None)
            if m:
                hits.append((m.start(), rule, m))
        if hits:
            _, rule, m = min(hits, key=lambda h: h[0])
            ev = _sentence(t, m.start(), m.end())
            each = [_value(x.group(2), x.group(3)) for x in _FSRA_EACH.finditer(ev)]
            amount = sum(each) if rule == "fsra_impose_penalty" and len(each) > 1 else _value(m.group(2), m.group(3))
            out.update(amount=amount, currency=_currency(m.group(1)),
                       rule=rule + ("_summed" if amount != _value(m.group(2), m.group(3)) else ""), evidence=ev)
    pd_m = re.search(_PRE_DISCOUNT, t, flags=re.I)
    if pd_m:
        out["pre_discount_amount"] = _value(pd_m.group(2), pd_m.group(3))
    return out


def pdf_text(path: Path) -> tuple[str, int]:
    import pymupdf
    with pymupdf.open(path) as doc:
        return "\n".join(p.get_text() for p in doc), doc.page_count


_OCR = None


def ocr_text(path: Path, dpi: int = 200) -> str:
    """OCR for scanned PDFs (no text layer). RapidOCR (ONNX, offline); English/Latin model."""
    global _OCR
    import numpy as np
    import pymupdf
    from rapidocr_onnxruntime import RapidOCR
    _OCR = _OCR or RapidOCR()
    parts = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            for attempt_dpi in (dpi, 150, 110):    # the ONNX runtime intermittently fails to allocate on a 16 GB box
                try:
                    pix = page.get_pixmap(dpi=attempt_dpi, colorspace=pymupdf.csGRAY)
                    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                    res, _ = _OCR(img)
                    parts.append(" ".join(x[1] for x in (res or [])))
                    break
                except Exception as e:  # noqa: BLE001 - record and move on; never crash the whole pass
                    log.warning("OCR %s page %d at %d dpi failed: %s", path.name, i + 1, attempt_dpi, type(e).__name__)
                    pix = img = None
            else:
                parts.append(f"[OCR FAILED: page {i + 1}]")
    return "\n".join(parts)


def document_text(path: Path, regulator: str, ocr: bool = True) -> tuple[str, int, str]:
    """(text, pages, method) - text layer first; OCR (cached) when the layer is under MIN_TEXT_CHARS."""
    text, pages = pdf_text(path)
    if len(text.strip()) >= MIN_TEXT_CHARS or not ocr:
        return text, pages, "text_layer"
    cache = TEXT_CACHE / regulator / (path.stem + ".ocr.txt")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(ocr_text(path), encoding="utf-8")
    return cache.read_text(encoding="utf-8"), pages, "ocr"


def _arabic_share(text: str) -> float:
    letters = re.findall(r"[A-Za-z؀-ۿ]", text)
    return round(sum("؀" <= c <= "ۿ" for c in letters) / len(letters), 3) if letters else 0.0


# ----------------------------------------------------------------------------- CBUAE re-index

def parse_cbuae_page(html: str, page_url: str) -> pd.DataFrame:
    """One row per 'Press Release' card: title, date and the PDF link inside that same card."""
    soup = BeautifulSoup(html, "lxml")
    rows = []
    for card in soup.select("div.card.scale-card"):
        ps = [p.get_text(" ", strip=True) for p in card.select("p")]
        h = card.select_one("h3.card-title")
        if not ps or ps[0] != "Press Release" or h is None:
            continue
        links = [a["href"] for a in card.select("a[href]") if ".pdf" in a["href"].lower()]
        rows.append({"date": ps[1] if len(ps) > 1 else None, "title": h.get_text(" ", strip=True),
                     "document_url": urljoin(page_url, links[0]) if len(links) == 1 else None,
                     "n_pdf_links_in_card": len(links), "source_url": page_url})
    return pd.DataFrame(rows)


def index_cbuae(session: requests.Session | None = None) -> dict:
    url = load_spec()["sources"]["CBUAE"]["index_page"]
    s = session or _session()
    r = s.get(url, timeout=90)
    if r.status_code in (401, 403, 429):
        raise CollectorBlocked(f"{url} answered HTTP {r.status_code}")
    r.raise_for_status()
    df = parse_cbuae_page(r.text, r.url)
    df.to_csv(CBUAE_INDEX, index=False, encoding="utf-8")
    register_raw("cbuae_press_releases", CBUAE_INDEX, origin=url, method="documents:index_cbuae",
                 collected_on=dt.date.today().isoformat(),
                 note="title/date/PDF link taken from the same card (fixes the 26 Nov position-based mis-links)")
    return {"ok": True, "press_releases": int(len(df)), "with_one_pdf": int((df.n_pdf_links_in_card == 1).sum())}


# ----------------------------------------------------------------------------- fetch (cached, polite)

def _doc_path(regulator: str, url: str) -> Path:
    return DOC_DIR / regulator / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.pdf"


def fetch(regulator: str, urls: list[str], session=None, sleep=time.sleep, refresh: bool = False) -> pd.DataFrame:
    spec = load_spec()["politeness"]
    s = session or _session(spec["user_agent"])
    d = DOC_DIR / regulator
    d.mkdir(parents=True, exist_ok=True)
    idx_f = d / "_index.csv"
    idx = pd.read_csv(idx_f) if idx_f.exists() else pd.DataFrame(columns=["url", "file", "http_status", "bytes", "sha256", "fetched_at"])
    last = 0.0
    for url in dict.fromkeys(urls):
        f = _doc_path(regulator, url)
        if f.exists() and not refresh:
            continue
        gap = spec["min_interval_s"] - (time.monotonic() - last)
        if last and gap > 0:
            sleep(gap)
        last = time.monotonic()
        rec = {"url": url, "file": f.name, "http_status": None, "bytes": 0, "sha256": None,
               "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        try:
            r = s.get(url, timeout=90)
            rec["http_status"] = r.status_code
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                f.write_bytes(r.content)
                rec.update(bytes=len(r.content), sha256=hashlib.sha256(r.content).hexdigest())
            elif r.status_code == 200:
                rec["http_status"] = "200-not-pdf"
        except requests.RequestException as e:
            rec["http_status"] = f"error: {type(e).__name__}"
        idx = pd.concat([idx[idx.url != url], pd.DataFrame([rec])], ignore_index=True)
        idx.to_csv(idx_f, index=False)
    return idx


# ----------------------------------------------------------------------------- review flags

MIN_PLAUSIBLE_AMOUNT = 1000      # no DFSA/CBUAE monetary sanction in the corpus is below this; smaller = misread
_MULTI = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:\w+\s+)?(exchange|bank|branch|hawala|"
                    r"insurance|finance|compan|firm|provider|individual)", re.I)
_PRES_FORMS = re.compile(r"[\ufb50-\ufdff\ufe70-\ufeff]")     # Arabic presentation forms = broken font mapping
_DOC_DATE = re.compile(r"\((\d{1,2}(?:st|nd|rd|th)? \w+ (\d{4}))\)")


def review_flags(rec: dict) -> list[str]:
    """Cases a human must look at before an amount is used; the amount itself is never 'corrected' here."""
    f, ev, text = [], rec.get("evidence") or "", rec.get("text") or ""
    if rec.get("amount") is not None:
        if re.search(r"ceases to be suspended|becomes payable|suspended (?:financial )?penalty|penalty[^.]{0,60}suspended", ev, re.I):
            f.append("suspended_penalty")
        if re.search(r"\bon each\b|\beach of\b|\bper (?:entity|provider)\b", ev, re.I):
            f.append("per_entity_amount")
        if _MULTI.search(rec.get("title") or ""):
            f.append("multiple_entities_total")
        if rec.get("text_method") == "ocr":
            f.append("ocr_text")
    if rec.get("category") in ("FMT Decision", "RAC Decision"):
        f.append("appeal_or_review_decision")
    if len(_PRES_FORMS.findall(text)) > 5:
        f.append("garbled_text_layer")
    m = _DOC_DATE.search(_norm(text)[:600])
    idx_year = re.search(r"(\d{4})", str(rec.get("date") or ""))
    if m and idx_year and m.group(2) != idx_year.group(1):
        f.append(f"date_conflict:document_says_{m.group(1).replace(' ', '_')}")
    return f


# ----------------------------------------------------------------------------- extract

def _rows(regulator: str) -> pd.DataFrame:
    if regulator == "DFSA":
        df = pd.read_csv(paths.RAW_DIR / "dfsa_regulatory_actions.csv")
        return df.rename(columns={"date_issued": "date"})[["date", "title", "category", "document_url"]]
    if regulator == "CBUAE":
        if not CBUAE_INDEX.exists():
            raise FileNotFoundError("run `python -m scenariosense documents index` first")
        df = pd.read_csv(CBUAE_INDEX)
        return df.assign(category="Press Release")[["date", "title", "category", "document_url"]]
    if regulator == "FSRA":
        df = pd.read_csv(paths.RAW_DIR / "adgm_fsra_regulatory_actions.csv", dtype=str)
        # "party - headline" so the same-action check reads the party the way it does for DFSA titles
        return df.assign(title=df["person"].fillna("") + " - " + df["title"].fillna(""))[
            ["date", "title", "category", "document_url"]]
    raise ValueError(f"no document source for {regulator}")


def extract(regulator: str, rows: pd.DataFrame, ocr: bool = True) -> pd.DataFrame:
    out = []
    for r in rows.itertuples(index=False):
        rec = {"regulator": regulator, "date": r.date, "title": r.title, "category": r.category,
               "source_url": r.document_url, "downloaded": False, "pages": None, "n_chars": 0, "arabic_share": None,
               "text": None, "text_method": None, "amount": None, "currency": None, "pre_discount_amount": None, "evidence": None,
               "rule": None}
        f = _doc_path(regulator, r.document_url) if isinstance(r.document_url, str) else None
        if f is not None and f.exists():
            text, pages, method = document_text(f, regulator, ocr=ocr)
            rec.update(downloaded=True, pages=pages, n_chars=len(text), text_method=method,
                       arabic_share=_arabic_share(text),
                       text=text, sha256=hashlib.sha256(f.read_bytes()).hexdigest(), **extract_amount(text, regulator))
        flags = review_flags(rec)
        if rec["amount"] is not None and rec["amount"] < MIN_PLAUSIBLE_AMOUNT:
            flags.append(f"implausible_amount_withheld:{rec['amount']:g}")
            rec["amount"] = None
        rec["review_flags"] = ";".join(flags)
        out.append(rec)
    df = pd.DataFrame(out)
    # the same action published in two documents (e.g. an Enforceable Undertaking and a Decision Notice)
    if len(df) and df.amount.notna().any():
        party = df.title.str.split(r"\s*\(|\s*-\s").str[0].str.strip().str.lower()
        anon = party.str.fullmatch(r"(?:an |the )?(?:authorised )?individual|a firm")   # unnamed: never 'the same' party
        key = party + "|" + df.amount.astype(str)
        dup = df.amount.notna() & ~anon & (df.source_url.groupby(key).transform("nunique") > 1)
        df.loc[dup, "review_flags"] = (df.loc[dup, "review_flags"] + ";same_action_other_document").str.lstrip(";")
    return df


# ----------------------------------------------------------------------------- pilot (pre-registered go/no-go)

PILOT_RULES = {"impose_penalty", "imposes_penalty", "penalty_of", "agreed_to_pay"}   # the rules as of the pilot
FINE_TYPE = {"Decision Notice", "Administrative Fine", "Consent Order", "Enforceable Undertaking"}


def _jsonable(v):
    return None if isinstance(v, float) and np.isnan(v) else v


def pilot(session=None, sleep=time.sleep) -> dict:
    """The pre-registered go/no-go. Runs once: the first result is the record and is never overwritten."""
    if PILOT_JSON.exists():
        res = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
        return {"already_run": True, **{k: v for k, v in res.items() if k != "documents"}}
    spec = load_spec()["pilot"]
    rows = _rows(spec["regulator"]).dropna(subset=["document_url"]).drop_duplicates("document_url")
    pick = np.random.default_rng(42).choice(len(rows), size=spec["n_documents"], replace=False)
    sample = rows.iloc[sorted(pick)]
    fetch(spec["regulator"], sample.document_url.tolist(), session=session, sleep=sleep)
    ex = extract(spec["regulator"], sample, ocr=False)   # as pre-registered: no OCR, pilot rules only
    ex = ex.assign(amount=[a if r in PILOT_RULES else None for a, r in zip(ex.amount, ex.rule)])
    n = len(ex)
    got = ex.amount.notna()
    fine_type = ex.category.isin(FINE_TYPE)
    res = {
        "spec_version": load_spec()["version"], "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "n_documents": n, "downloaded": int(ex.downloaded.sum()),
        "amount_yield": round(float(got.mean()), 3), "amounts_found": int(got.sum()),
        "go": bool(got.mean() >= 0.5),
        "amount_yield_fine_type": round(float(got[fine_type].mean()), 3) if fine_type.any() else None,
        "n_fine_type": int(fine_type.sum()),
        "text_yield": round(float((ex.n_chars >= 500).mean()), 3),
        "documents": [{k: _jsonable(v) for k, v in d.items()} for d in ex.drop(columns=["text"]).to_dict(orient="records")],
    }
    PILOT_JSON.write_text(json.dumps(res, indent=2, default=str, allow_nan=False), encoding="utf-8")
    return {k: v for k, v in res.items() if k != "documents"}


def write_text_files(df: pd.DataFrame) -> list[str | None]:
    """One plain-text file per downloaded document (what annotators open); returns repo-relative paths."""
    out = []
    for r in df.itertuples(index=False):
        if not r.downloaded or not isinstance(r.text, str):
            out.append(None)
            continue
        f = TEXT_CACHE / r.regulator / (_doc_path(r.regulator, r.source_url).stem + ".txt")
        f.parent.mkdir(parents=True, exist_ok=True)
        header = (f"SOURCE: {r.source_url}\nREGULATOR: {r.regulator} | {r.category} | {r.date} | {r.title}\n"
                  f"TEXT: {r.text_method}{' (OCR - may contain misreads)' if r.text_method == 'ocr' else ''}\n\n")
        f.write_text(header + r.text, encoding="utf-8")
        out.append(f.relative_to(paths.ROOT).as_posix())
    return out


def run(regulators: tuple[str, ...] = ("DFSA", "CBUAE", "FSRA"), session=None, sleep=time.sleep) -> dict:
    frames, summary = [], {}
    for reg in regulators:
        rows = _rows(reg)
        fetch(reg, rows.document_url.dropna().tolist(), session=session, sleep=sleep)
        ex = extract(reg, rows)
        frames.append(ex)
        summary[reg] = {"rows": int(len(ex)), "downloaded": int(ex.downloaded.sum()),
                        "with_text_500": int((ex.n_chars >= MIN_TEXT_CHARS).sum()),
                        "ocr": int((ex.text_method == "ocr").sum()), "with_amount": int(ex.amount.notna().sum())}
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    df["text_file"] = write_text_files(df)
    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    return {"ok": True, "file": OUT.relative_to(paths.ROOT).as_posix(), **summary}
