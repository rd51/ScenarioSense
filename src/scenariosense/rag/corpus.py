"""Retrieval corpus for S3 (config/rag.yaml): one row per chunk, with everything the time guard and the evidence gate
need - event id, action date and its precision, source URL, source kind, document hash and character offsets.

Collections
    uae_precedents   UAE decision documents (>= 500 chars of text) or, failing that, the event description
    us_precedents    US enforcement event descriptions
    regulation       CBUAE C 1/2026: saved full text if present, else the verified article index (labelled as such)
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import yaml

from .. import paths
from ..data.schema import UAE_REGULATORS

CONFIG = paths.CONFIG_DIR / "rag.yaml"
RULEBOOK_DIR = paths.RAW_DIR / "documents" / "CBUAE_RULEBOOK"
UAE_PROFILE = paths.CONFIG_DIR / "jurisdictions" / "uae.yaml"
MIN_DOC_CHARS = 500
COLUMNS = ["chunk_id", "collection", "source_kind", "event_id", "regulator", "jurisdiction", "action_date", "date_hi",
           "date_precision", "entity", "title", "text", "char_start", "char_end", "source_url", "doc_sha256",
           "article_id", "amount_usd"]


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", str(t or "").replace("\x00", " ")).strip()


def chunk_words(text: str, words: int, overlap: int, min_words: int) -> list[tuple[int, int, str]]:
    """Overlapping word windows over `text` -> (char_start, char_end, chunk). Offsets index the cleaned text, so a
    quote can be traced back to its exact place. A trailing window shorter than min_words is merged backwards."""
    text = _clean(text)
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not spans:
        return []
    step = max(1, words - overlap)
    out = []
    for s in range(0, len(spans), step):
        e = min(len(spans), s + words)
        if out and e - s < min_words:
            break
        out.append((spans[s][0], spans[e - 1][1], text[spans[s][0]:spans[e - 1][1]]))
        if e == len(spans):
            break
    return out


def date_hi(action_date: pd.Series, precision: pd.Series) -> pd.Series:
    """Last day an action date can denote: the date itself (day precision) or the month's last day (month)."""
    d = pd.to_datetime(action_date)
    month_end = d + pd.offsets.MonthEnd(0)
    return d.where(precision.fillna("day").ne("month"), month_end)


def _event_rows(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    ev["date_hi"] = date_hi(ev["action_date"], ev["date_precision"])
    return ev


def uae_chunks(ev: pd.DataFrame, docs: pd.DataFrame | None, cfg: dict) -> list[dict]:
    c = cfg["chunking"]
    uae = _event_rows(ev[ev["regulator"].isin(UAE_REGULATORS) & ev["is_enforcement"].fillna(False).astype(bool)])
    text_by_url = {}
    if docs is not None and len(docs):
        d = docs[docs["text"].fillna("").str.len() >= MIN_DOC_CHARS]
        text_by_url = {u: (t, s) for u, t, s in zip(d["source_url"], d["text"], d["sha256"])}
    rows = []
    for _, r in uae.iterrows():
        doc = text_by_url.get(r["source_url"])
        if doc:
            kind, body, sha = "decision_document", doc[0], doc[1]
        else:
            kind, body = "event_description", r["description"]
            sha = r["source_sha256"]
        for k, (a, b, t) in enumerate(chunk_words(body, c["words"], c["overlap"], c["min_words"])):
            rows.append({"chunk_id": f"{r['event_id']}#{k}", "collection": "uae_precedents", "source_kind": kind,
                         "event_id": r["event_id"], "regulator": r["regulator"], "jurisdiction": r["jurisdiction"],
                         "action_date": r["action_date"], "date_hi": r["date_hi"],
                         "date_precision": r["date_precision"], "entity": r["entity"], "title": _clean(r["description"])[:200],
                         "text": t, "char_start": a, "char_end": b, "source_url": r["source_url"], "doc_sha256": sha,
                         "article_id": None, "amount_usd": r["amount_usd"]})
    return rows


def us_chunks(ev: pd.DataFrame) -> list[dict]:
    us = _event_rows(ev[~ev["regulator"].isin(UAE_REGULATORS) & ev["is_enforcement"].fillna(False).astype(bool)])
    us = us[us["description"].fillna("").str.strip().ne("")]
    t = (us["entity"].fillna("").astype(str) + " - " + us["description"].fillna("").map(_clean)).str.strip(" -")
    return [{"chunk_id": f"{e}#0", "collection": "us_precedents", "source_kind": "event_description", "event_id": e,
             "regulator": reg, "jurisdiction": j, "action_date": d, "date_hi": dh, "date_precision": p, "entity": ent,
             "title": x[:200], "text": x, "char_start": 0, "char_end": len(x), "source_url": u, "doc_sha256": sha,
             "article_id": None, "amount_usd": amt}
            for e, reg, j, d, dh, p, ent, x, u, sha, amt in zip(
                us["event_id"], us["regulator"], us["jurisdiction"], us["action_date"], us["date_hi"],
                us["date_precision"], us["entity"], t, us["source_url"], us["source_sha256"], us["amount_usd"])]


def _rulebook_text() -> tuple[str, str, str] | None:
    """(text, file name, sha256) of a saved Rulebook copy, if the user put one in RULEBOOK_DIR."""
    if not RULEBOOK_DIR.exists():
        return None
    for f in sorted(RULEBOOK_DIR.iterdir()):
        if f.suffix.lower() in (".html", ".htm", ".txt", ".pdf") and f.stat().st_size > 5000:
            data = f.read_bytes()
            if f.suffix.lower() == ".pdf":
                from ..data.documents import document_text

                text = document_text(f, "CBUAE")[0]
            elif f.suffix.lower() == ".txt":
                text = data.decode("utf-8", errors="replace")
            else:
                from bs4 import BeautifulSoup

                text = BeautifulSoup(data, "lxml").get_text(" ")
            return _clean(text), f.name, hashlib.sha256(data).hexdigest()
    return None


def regulation_chunks(cfg: dict) -> tuple[list[dict], str]:
    prof = yaml.safe_load(UAE_PROFILE.read_text(encoding="utf-8"))
    ai = prof["regulatory"]["article_index"]
    url = ai["source"].split(": ", 1)[-1].strip() if "http" in ai["source"] else ""
    url = url[url.find("http"):] if "http" in url else url
    saved = _rulebook_text()
    base = {"collection": "regulation", "event_id": None, "regulator": "CBUAE", "jurisdiction": "UAE",
            "action_date": None, "date_hi": None, "date_precision": None, "entity": None, "amount_usd": None,
            "source_url": url}
    rows = []
    if saved:
        text, name, sha = saved
        parts = list(re.finditer(r"\bArticle\s+\(?(\d{1,2})\)?\b", text))
        c = cfg["chunking"]
        for i, m in enumerate(parts):
            seg = text[m.start(): parts[i + 1].start() if i + 1 < len(parts) else len(text)]
            for k, (a, b, t) in enumerate(chunk_words(seg, c["words"], c["overlap"], c["min_words"])):
                rows.append({**base, "chunk_id": f"C1-2026-art{m.group(1)}#{i}.{k}", "source_kind": "regulation_text",
                             "title": f"C 1/2026 Article {m.group(1)}", "text": t, "char_start": m.start() + a,
                             "char_end": m.start() + b, "doc_sha256": sha, "article_id": m.group(1)})
        return rows, f"full text from {name}"
    sha = hashlib.sha256(UAE_PROFILE.read_bytes()).hexdigest()
    for a in ai["articles"]:
        if a.get("status") != "confirmed":
            continue
        subs = "; ".join(f"{k}: {v}" for k, v in (a.get("sub_clauses") or {}).items())
        t = f"CBUAE C 1/2026 Article {a['id']} - {a['title']}." + (f" Sub-clauses: {subs}." if subs else "")
        rows.append({**base, "chunk_id": f"C1-2026-art{a['id']}", "source_kind": "regulation_index",
                     "title": f"C 1/2026 Art. {a['id']} {a['title']}", "text": t, "char_start": 0, "char_end": len(t),
                     "doc_sha256": sha, "article_id": str(a["id"])})
    return rows, "article index (verified titles, sub-clause summaries in project wording) - no saved full text"


def build_corpus(ev: pd.DataFrame | None = None, docs: pd.DataFrame | None = None,
                 cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or load_config()
    if ev is None:
        ev = pd.read_parquet(paths.EVENTS_PARQUET)
    if docs is None:
        from ..data.documents import OUT as DOCS

        docs = pd.read_parquet(DOCS) if Path(DOCS).exists() else None
    reg, reg_note = regulation_chunks(cfg)
    rows = uae_chunks(ev, docs, cfg) + us_chunks(ev) + reg
    df = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("action_date", "date_hi"):
        df[col] = pd.to_datetime(df[col])
    if not df["chunk_id"].is_unique:
        raise ValueError("duplicate chunk ids in the corpus")
    if df["source_url"].fillna("").eq("").any():
        raise ValueError("every chunk needs a source_url (CLAUDE.md golden rule)")
    info = {"chunks": len(df), "by_collection": df["collection"].value_counts().to_dict(),
            "by_source_kind": df["source_kind"].value_counts().to_dict(),
            "uae_events": int(df.loc[df["collection"] == "uae_precedents", "event_id"].nunique()),
            "regulation_source": reg_note}
    return df, info
