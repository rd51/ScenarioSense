"""ADGM Financial Services Regulatory Authority (FSRA) regulatory actions - UAE (Abu Dhabi Global Market) overlay.

    python -m scenariosense collect adgm      -> data/raw/adgm_fsra_regulatory_actions.csv

The public 'FSRA Regulatory Actions' page renders its table from the site's own pagination endpoint; this collector
asks that endpoint for each page exactly as the page's 'next' button does (same parameters, generic User-Agent,
2 s apart). Registration Authority actions (company-registry matters such as late filings) are a different page and
are not financial-services enforcement, so they are not collected.
"""

from __future__ import annotations

import json
import time

import pandas as pd
import requests

from . import GENERIC_UA, CollectorBlocked, _save

ADGM_FSRA_PAGE = ("https://www.adgm.com/operating-in-adgm/additional-obligations-of-financial-services-entities/"
                  "enforcement/regulatory-actions")
ADGM_ENDPOINT = "https://www.adgm.com/RegulatoryTable/GetRegulatoryItemsAfterFilterationPagination"
CONTENT_ID = "84284"          # the FSRA table's content id, read from the page source on 14 Dec 2026
PER_PAGE = 10                 # the page's own default


def _page(s: requests.Session, page: int) -> dict:
    body = {"query": "", "category": "", "itemsperpage": str(PER_PAGE), "currentpage": str(page),
            "contentid": CONTENT_ID, "sortby": "date#desc", "externalpreview": False}
    r = s.post(ADGM_ENDPOINT, json=body, timeout=60, headers={"Referer": ADGM_FSRA_PAGE})
    if r.status_code in (401, 403, 429):
        raise CollectorBlocked(f"ADGM answered HTTP {r.status_code} - not bypassed by design")
    r.raise_for_status()
    data = r.json()
    return json.loads(data) if isinstance(data, str) else data      # the endpoint returns JSON inside a JSON string


def parse_items(data: dict) -> list[dict]:
    rows = []
    for it in data.get("RegulatoryTableItems") or []:
        rows.append({"date": str(it.get("date") or "").strip(), "title": str(it.get("title") or "").strip(),
                     "person": str(it.get("person") or "").strip(), "category": str(it.get("category") or "").strip(),
                     "document_url": str(it.get("actionlink") or "").strip(), "listing_url": ADGM_FSRA_PAGE})
    return rows


def collect_adgm(delay: float = 2.0, max_pages: int = 100) -> dict:
    s = requests.Session()
    s.headers.update({"User-Agent": GENERIC_UA})
    first = _page(s, 1)
    total = int(first.get("TotalItems") or 0)
    rows = parse_items(first)
    pages = -(-total // PER_PAGE)
    for p in range(2, min(pages, max_pages) + 1):
        time.sleep(delay)
        rows += parse_items(_page(s, p))
    df = pd.DataFrame(rows, columns=["date", "title", "person", "category", "document_url", "listing_url"])
    if len(df) != total:
        raise RuntimeError(f"ADGM listed {total} items but {len(df)} were returned - not saved")
    dup = int(df.duplicated().sum())
    out = _save(df.drop_duplicates(), "adgm_fsra_regulatory_actions", ADGM_FSRA_PAGE,
                note=f"{pages} pages of {PER_PAGE} from the page's own pagination endpoint; {dup} exact repeats dropped")
    out.update(total_listed=total, pages=pages)
    return out
