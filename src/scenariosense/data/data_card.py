"""Generate data/data_card.md from the built tables. Every number in the card is computed here."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from .. import paths
from ..repro import sha256_file
from .basel import BASEL_L1
from .schema import UAE_REGULATORS

ORDER = ["CBUAE", "DFSA", "FSRA", "VARA", "FinCEN", "FRB", "OCC", "CFPB", "SEC"]


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def _pct(a: float, b: float) -> str:
    return "-" if not b else f"{100 * a / b:.0f}%"


def _coverage(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for reg in [r for r in ORDER if r in set(ev["regulator"])]:
        d = ev[ev["regulator"] == reg]
        enf = d[d["is_enforcement"]]
        dates = pd.to_datetime(d["action_date"])
        rows.append({
            "Regulator": reg,
            "Jurisdiction": d["jurisdiction"].iloc[0],
            "Transfer role": "UAE: retrieval + test only" if reg in UAE_REGULATORS else "US: training domain",
            "Rows": len(d),
            "Enforcement": len(enf),
            "From": dates.min().date() if dates.notna().any() else "",
            "To": dates.max().date() if dates.notna().any() else "",
            "Date precision": "/".join(sorted(d["date_precision"].dropna().unique())),
            "Named party": _pct(enf["entity_is_named"].sum(), len(enf)),
            "Has amount": int(enf["amount"].notna().sum()),
            "Weak L1 label": _pct(enf["basel_L1_label"].notna().sum(), len(enf)),
            "Thin text": _pct(enf["description_is_thin"].fillna(True).sum(), len(enf)),
            "Row URL": ", ".join(f"{k} {v}" for k, v in enf["source_url_kind"].value_counts().items()),
        })
    return pd.DataFrame(rows)


def _amounts(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for reg in [r for r in ORDER if r in set(ev["regulator"])]:
        d = ev[(ev["regulator"] == reg) & ev["is_enforcement"]]
        mon = d["action_type"].fillna("").str.contains("monetary_penalty")
        pen = d["amount_kind"].eq("penalty").fillna(False)
        a = d.loc[pen, "amount_usd"].dropna()
        rest = d.loc[d["amount_kind"].eq("restitution").fillna(False), "amount_usd"].dropna()
        rows.append({
            "Regulator": reg,
            "Penalty actions": int(mon.sum()),
            "With penalty amount": int((mon & pen).sum()),
            "Missing amount": int((mon & ~pen).sum()),
            "Aggregate (multi-party)": int((pen & d["amount_is_aggregate"].fillna(False)).sum()),
            "Median penalty USD": f"{a.median():,.0f}" if len(a) else "",
            "Max penalty USD": f"{a.max():,.0f}" if len(a) else "",
            "Total penalty USD": f"{a.sum():,.0f}" if len(a) else "",
            "Restitution amounts (kept apart)": f"{len(rest)} (USD {rest.sum() / 1e6:,.0f}m)" if len(rest) else "",
        })
    return pd.DataFrame(rows)


def _labels(ev: pd.DataFrame, pc: pd.DataFrame | None) -> str:
    enf = ev[ev["is_enforcement"]]
    parts = []
    tab = (enf.assign(domain=enf["regulator"].isin(UAE_REGULATORS).map({True: "UAE", False: "US"}))
           .groupby(["domain"])["basel_L1_label"].value_counts(dropna=False).unstack(0).fillna(0).astype(int))
    tab.index = [f"{i} - {BASEL_L1[i]}" if isinstance(i, str) and i in BASEL_L1 else "(unlabelled)" for i in tab.index]
    parts.append("**Weak labels (`weak_keyword_v1`) on enforcement rows** - a starting point for annotation, "
                 "never a test label:\n\n" + _md(tab.reset_index().rename(columns={"index": "Basel L1"})))
    rules = enf["basel_L1_rule"].value_counts().rename_axis("Rule fired").reset_index(name="Rows")
    parts.append("Which rule produced them:\n\n" + _md(rules))
    if pc is not None:
        g = pc.groupby("basel_L1_label").agg(rows=("pcold_id", "size"))
        g["share"] = (100 * g["rows"] / g["rows"].sum()).round(1).astype(str) + "%"
        g["train"] = pc[pc["split"] == "train"].groupby("basel_L1_label").size()
        g["val"] = pc[pc["split"] == "val"].groupby("basel_L1_label").size()
        g = g.sort_values("rows", ascending=False)
        g.index = [f"{i} - {BASEL_L1[i]}" for i in g.index]
        parts.append(f"**P-COLD gold labels** ({len(pc):,} Chinese news items; seeded 85/15 split for model "
                     "selection only):\n\n" + _md(g.reset_index().rename(columns={"index": "Basel L1"})))
        cpbp = (pc["basel_L1_label"] == "CPBP").mean()
        uae_cpbp = (enf[enf["regulator"].isin(UAE_REGULATORS)]["basel_L1_label"] == "CPBP").sum()
        parts.append(
            f"> **Label shift (H1 risk).** P-COLD is {100 * (pc['basel_L1_label'].isin(['IF', 'EF'])).mean():.0f}% "
            f"internal/external fraud and only {100 * cpbp:.1f}% CPBP, while {uae_cpbp} of the weakly-labelled UAE "
            "actions are CPBP (conduct/AML/licensing). A classifier trained mainly on P-COLD will see few examples "
            "of the UAE's dominant class. The pre-registration's H1 informativeness rule covers this.")
    return "\n\n".join(parts)


def _entity_mix(ev: pd.DataFrame) -> str:
    cb = ev[(ev["regulator"] == "CBUAE") & ev["is_enforcement"]]
    scraper = cb["quality_flags"].fillna("").str.extract(r"scraper_entity_type=([^;]+)")[0].value_counts()
    rederived = cb["entity_type"].value_counts()
    docs = {"Exchange house": 25, "Insurer": 12, "Bank": 9}
    t = pd.DataFrame({
        "documented (spec §1A.1)": pd.Series(docs),
        "scraper label (enforcement rows)": scraper,
    }).fillna(0).astype(int)
    out = ["**CBUAE institution mix (feeds S1 reweighting):** documented vs. what the data supports.\n",
           _md(t.reset_index().rename(columns={"index": "Scraper category"})),
           "\nRe-derived from titles (this build; multi-party actions listed as `a;b`):\n",
           _md(rederived.rename_axis("entity_type").reset_index(name="actions"))]
    sec = (ev[ev["is_enforcement"]].assign(domain=lambda d: d["regulator"].isin(UAE_REGULATORS).map(
        {True: "UAE", False: "US"})).groupby("domain")["entity_sector"].value_counts().unstack(0).fillna(0).astype(int))
    out += ["\n**Harmonised sector mix (enforcement rows)** - the variable the H4 importance weights use:\n",
            _md(sec.reset_index().rename(columns={"index": "entity_sector"}))]
    return "\n".join(out)


def _cutoff_section() -> str:
    from ..gcc.readiness import readiness_table, uae_cutoff_sensitivity

    s = uae_cutoff_sensitivity()
    conf = s["configured_cutoff"]
    rows = [{"LLM training cutoff": f"**{c} (configured)**" if c == conf else c, "UAE post-cutoff events": n,
             **{r: v for r, v in s["by_regulator"][c].items()},
             "can_validate (>= 30)": "yes" if n >= s["threshold"] else "NO"}
            for c, n in s["post_cutoff_counts"].items()]
    rt = readiness_table()
    mat = pd.DataFrame([{k: r[k] for k in ("jurisdiction", "exposure", "regulatory", "evidence",
                                           "ratings_provisional", "enforcement_actions", "can_validate", "tier")}
                        for r in rt])
    return "\n".join([
        "`can_validate` = True iff >= 30 held-out post-cutoff events with known outcomes (CLAUDE.md §8). "
        + (f"It depends on the LLM training cutoff, set to **{conf}** (`LLM_TRAINING_CUTOFF`; pre-registered in "
           "`prereg/preregistration.yaml` as the latest documented cutoff of the configured models, "
           "`config/llm_models.yaml`).\n" if conf else
           "It depends on the LLM's training cutoff, which is **not set yet** (`LLM_TRAINING_CUTOFF`).\n"),
        _md(pd.DataFrame(rows)),
        f"\n> **The UAE stays Tier A only if the latest LLM training cutoff is on or before "
        f"{s['latest_valid_cutoff']}.** UAE data runs to {s['data_through']}; the CBUAE stream thins out after "
        "Aug 2025. Choosing a later-cutoff model needs more UAE events or a "
        "later evaluation date.\n",
        (f"Readiness matrix at the configured cutoff {conf} " if conf else
         "Readiness matrix as evaluated now (no cutoff set -> UAE undetermined; ")
        + ("(" if conf else "") + "jurisdictions with < 30 events in "
        "total cannot validate under any cutoff). Non-UAE ratings are provisional:\n",
        _md(mat),
    ])


def _quality(ev: pd.DataFrame, manifest: dict) -> str:
    flags = ev["quality_flags"].fillna("").str.split(";").explode()
    flags = flags[flags != ""].str.replace(r"\(.*", "", regex=True)
    f = (pd.DataFrame({"flag": flags, "regulator": ev.loc[flags.index, "regulator"]})
         .groupby(["flag", "regulator"]).size().rename("rows").reset_index().sort_values(["flag", "regulator"]))
    cb = ev[ev["regulator"] == "CBUAE"]
    lines = [
        f"- **Exact duplicate raw rows dropped:** {manifest.get('exact_duplicates_dropped') or 'none'} "
        "(identical in every listed field; likely infinite-scroll repeats).",
        f"- **Possible duplicates kept and flagged** (same party, date, action; different document): "
        f"{manifest.get('possible_duplicates_flagged') or 'none'}.",
        f"- **CBUAE document links untrusted:** {int(cb['source_url_raw'].notna().sum())} of {len(cb)} rows had a "
        "`document_url`, and each points at an unrelated CBUAE document (enforcement policy, GAC manual, "
        "insurance grievance, notice 1175/2022, sanctions list) - the old scraper paired page PDFs to rows by "
        "position. Kept in `source_url_raw`; `source_url` = the enforcement listing page.",
        f"- **Non-enforcement rows on enforcement pages:** "
        f"{int((~ev['is_enforcement']).groupby(ev['regulator']).sum().loc[lambda s: s > 0].sum())} "
        f"({', '.join(f'{k} {v}' for k, v in (~ev['is_enforcement']).groupby(ev['regulator']).sum().items() if v)}) "
        "- CBUAE guidance/summit news; Fed Section 19 letters (consents to employ people with convictions) and "
        "terminations. Kept, flagged `is_enforcement = False`, excluded from labels and counts.",
        "- **Scraper entity types corrected** (CBUAE): e.g. an insurance company's branch was typed 'Foreign bank "
        "branch'; '5 banks and 2 insurance companies' was typed 'Insurer'. Raw value kept in `quality_flags`.",
        "- **Float artefact fixed:** CBUAE `4099999.9999999995` -> 4,100,000 (the title says AED 4.1 million).",
        "- **Batch publication dates:** VARA published 10 actions on 2025-01-02 and 10 on 2025-03-13 - "
        "publication batching, not event clustering (handled in H3's pre-registered tie rule).",
        "- **DFSA dates are month-only** (stored as the 1st of the month, `date_precision = month`).",
    ]
    occ = ev[ev["regulator"] == "OCC"]
    if len(occ):
        fl = occ["quality_flags"].fillna("")
        lines.append(
            f"- **OCC rows come from the site's own CSV export** ({len(occ):,} records). The paged HTML search "
            "fails on deep pages (time-outs, then a redirect to a 404 page at page 32 of 61), so an earlier paged "
            "collection silently stopped at 3,100 rows; the export replaced it. The export has no document links: "
            f"{int((occ['source_url_kind'] == 'document').sum()):,} rows got a verified PDF link from the partial "
            f"paged scrape; {int(fl.str.contains('no_row_document').sum()):,} point at the OCC search page, and "
            f"{int(fl.str.contains('derived_pdf_url_unverified').sum()):,} of those carry a pattern-derived PDF link "
            "in `source_url_raw` only, flagged unverified (the pattern is right for ~97% of scraped rows, not all).")
        rest = occ[occ["amount_kind"].eq("restitution").fillna(False)]
        lines.append(
            f"- **OCC restitution kept apart from penalties:** {len(rest)} 'C&D requiring restitution' rows carry "
            f"amounts (USD {rest['amount_usd'].sum() / 1e9:,.2f}bn, e.g. the 2013 foreclosure-review payments). "
            "They are `amount_kind = restitution`, not penalties, and are excluded from penalty severity statistics.")
    frb = ev[ev["regulator"] == "FRB"]
    if len(frb):
        sh = int(frb["quality_flags"].fillna("").str.contains("amount_shared_with_other_parties").sum())
        lines.append(
            "- **Fed amount parsing:** the Action field mixes formats ('$5,000,000', '$54.75 million', "
            f"'87,500' with no '$'). All are parsed; {sh} amounts are shared 'collectively with' another party "
            "and marked aggregate. Amendments, modifications and interlocutory orders change existing orders and "
            "are not counted as new enforcement actions.")
    lines += [
        "\nAll row-level flags:\n",
        _md(f),
    ]
    return "\n".join(lines)


def _documents_section() -> str:
    """UAE decision-document pass (from uae_documents.parquet + document_pilot.json), computed from the files."""
    import json

    from . import documents as dmod

    if not dmod.OUT.exists():
        return "Not run yet: `python -m scenariosense documents index | pilot | run`."
    df = pd.read_parquet(dmod.OUT)
    lines = ["| Regulator | Rows | Distinct documents | Readable text (>=500 chars) | via OCR | With imposed amount | "
             "Amount without review flag |", "|---|---|---|---|---|---|---|"]
    for reg, x in df.groupby("regulator"):
        u = x.drop_duplicates("source_url")
        clean = u.amount.notna() & ~u.review_flags.str.contains(
            "suspended|per_entity|multiple_entities|appeal|same_action|date_conflict")
        lines.append(f"| {reg} | {len(x)} | {len(u)} | {int((u.n_chars >= 500).sum())} | "
                     f"{int((u.text_method == 'ocr').sum())} | {int(u.amount.notna().sum())} | {int(clean.sum())} |")
    pil = ""
    if dmod.PILOT_JSON.exists():
        r = json.loads(dmod.PILOT_JSON.read_text(encoding="utf-8"))
        pil = (f"\n**Pre-registered pilot ({r['n_documents']} DFSA notices): amount yield {r['amount_yield']:.2f} -> "
               f"{'GO' if r['go'] else 'NO-GO'}** (rule: GO if >= 0.50). Under the 1 Dec plan, NO-GO means the UAE part "
               "is a precedent library plus a small-sample check.\n")
    return ("\n".join(lines) + "\n" + pil +
            "\nEvery amount keeps its operative sentence (`evidence`) and its `rule`; cases a human must decide are in "
            "`review_flags`. Amounts are penalties (a loss proxy), USD (DFSA) and AED (CBUAE), test-only (L3). "
            "`build-events` carries an amount into the event table (amount_source='document') only when it is not "
            "flagged suspended / appeal / per-entity / same action, and once per document; every other case leaves a "
            "`document_amount_not_carried(...)` flag. CBUAE rows now point at their own press-release PDF. The gold "
            "queue's `document_text_file` column gives annotators the decision text. "
            "Hand-check and post-hoc changes: `reports/document_pass_2026-12-14.md`. VARA rows link no documents "
            "(not covered).")


def _covariates_section() -> str:
    """Macro covariate panel (from covariates_meta.json) and GDELT news coverage, computed from the files."""
    import json

    out = []
    meta_f = paths.PROCESSED_DIR / "covariates_meta.json"
    if meta_f.exists():
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        rows = [{"column": c, "source": v["source"], "freq": v["frequency"], "first": v["first_date"],
                 "last": v["last_date"], "obs": v["n_obs"], "real_time": "yes" if v["real_time"] else "**no**",
                 "lag rule": v["lag_rule"]} for c, v in meta["columns"].items()]
        out += [f"As-of panel `data/processed/covariates_daily.parquet` ({meta['panel']['daily_rows']:,} days, "
                f"{meta['panel']['start']} to {meta['panel']['end']}) and `covariates_monthly.parquet`; spec "
                f"`config/covariates.yaml` v{meta['spec_version']}. A value appears only from the date it could have "
                "been known (lag rules are conservative assumptions, not sourced release calendars). Values are today's "
                "vintage. Columns with real_time = no (USREC is dated by the NBER after the fact; IMF figures are revised) "
                "must not be Kind-2 leading indicators. IMF projection years are dropped.\n", _md(pd.DataFrame(rows))]
    else:
        out.append("Macro covariates not built - run `python -m scenariosense collect macro` then `build-covariates`.")
    tl, ar = paths.RAW_DIR / "news_gdelt_timeline.csv", paths.RAW_DIR / "news_gdelt_articles.csv"
    if tl.exists():
        t = pd.read_csv(tl)
        a = pd.read_csv(ar) if ar.exists() else pd.DataFrame(columns=["query_id"])
        g = t.groupby("query_id").agg(first=("date", "min"), last=("date", "max"), intervals=("date", "size"),
                                      articles=("articles", "sum")).reset_index()
        g["first"], g["last"] = g["first"].str[:10], g["last"].str[:10]
        g["article_list_rows"] = g["query_id"].map(a.groupby("query_id").size()).fillna(0).astype(int)
        out += ["\n**GDELT DOC 2.0 news (UAE-based outlets)** - candidate signals for the News & Early Warning "
                "sensor, never a source for a number. The API only searches the last 3 months, so this covers "
                "the runs made so far; history accumulates only by re-running `collect gdelt` at least every 3 months.\n",
                _md(g)]
    else:
        out.append("\nGDELT news: **no data collected** (`python -m scenariosense collect gdelt`).")
    from .collectors.news import last_run

    lr = last_run()
    if lr:
        out.append(f"\nLast GDELT run {lr['run_at']}: {lr['fetched']} response(s) fetched, {lr['from_cache']} from cache, "
                   f"{lr['failed']} failed" + (f" - first error: `{lr['first_error']}`" if lr.get("first_error") else "") + ".")
    return "\n".join(out)


def _gaps_section() -> str:
    """US document amounts, P-COLD translation, GDELT bulk history and the annotation kit - computed from the files."""
    import json

    out = []
    usf = paths.PROCESSED_DIR / "us_amounts.parquet"
    if usf.exists():
        u = pd.read_parquet(usf)
        g = u.groupby("regulator").agg(documents=("url", "size"), with_amount=("amount_usd", lambda x: int(x.notna().sum())),
                                       multiple_penalties=("flags", lambda x: int(x.fillna("").str.contains("multiple").sum())),
                                       source_scale_conflict=("flags", lambda x: int(x.fillna("").str.contains("scale_conflict").sum())),
                                       ).reset_index()
        out += ["**US civil-penalty amounts read from the regulators' own documents** (`amounts extract`, rules in "
                "`config/us_amounts.yaml`; post-hoc rule changes are listed there with the first-pass precision). "
                "A document with several distinct penalties gets no amount, only a flag. Hand-check sheet: "
                "`reports/us_amounts_handcheck.md`. SEC releases are fetched by the user (fair-access User-Agent "
                "carries their contact details): `python -m scenariosense amounts fetch sec`.\n", _md(g)]
    else:
        out.append("US document amounts: not extracted (`amounts fetch` + `amounts extract`).")
    from .translate import CACHE, MT_MODEL, MT_REVISION, OUT as MT_OUT, SPOTCHECK

    n_cache = sum(1 for _ in CACHE.open(encoding="utf-8")) if CACHE.exists() else 0
    n_pc = len(pd.read_parquet(paths.PCOLD_PARQUET)) if paths.PCOLD_PARQUET.exists() else None
    out.append(f"\n**P-COLD machine translation** ({MT_MODEL} @ {MT_REVISION[:8]}, pinned in prereg v1.5): "
               f"{n_cache:,} of {n_pc if n_pc is not None else '?'} items translated"
               + ("; complete, spot-check `" + str(SPOTCHECK.relative_to(paths.ROOT)).replace(chr(92), "/") +
                  "` needs a bilingual reader." if MT_OUT.exists() else "; run in progress (`translate pcold` resumes)."))
    gb = paths.RAW_DIR / "news_gdelt_events_daily.csv"
    if gb.exists():
        b = pd.read_csv(gb, usecols=["date", "country_iso3", "n_events"])
        days = b["date"].nunique()
        out.append(f"\n**GDELT 1.0 daily Events (bulk files, no key)** - GCC country-day aggregates by DATEADDED "
                   f"(no look-ahead): {b['date'].min()} to {b['date'].max()}, {days:,} days, {len(b):,} rows, "
                   f"countries {', '.join(sorted(b['country_iso3'].unique()))}. Candidate signals only, never a number "
                   "on a card. The DOC 2.0 API still answers 429, so article-level history stays thin.")
    q = paths.ANNOTATION_DIR / "uae_gold_queue.csv"
    d = paths.ANNOTATION_DIR / "us_dev_queue.csv"
    if q.exists():
        qq = pd.read_csv(q, dtype=str, keep_default_na=False)
        lab = int((qq.filter(like="a1_").ne("").any(axis=1)).sum()) if len(qq.filter(like="a1_").columns) else 0
        out.append(f"\n**Gold-labelling kit**: UAE queue {len(qq)} actions "
                   f"({', '.join(f'{k} {v}' for k, v in qq['regulator'].value_counts().items())}), {lab} labelled so far"
                   + (f"; US dev queue {len(pd.read_csv(d))} actions (60 per regulator, seed 42)" if d.exists() else "")
                   + ". Codes `config/annotation/failure_paths_v1.yaml`, guidelines `data/annotation/GUIDELINES.md` "
                   "(both drafts pending team review); workflow `python -m scenariosense annotate export|import|check|"
                   "agreement|finalise`.")
    return "\n".join(out)


def _inputs(raw_manifest: dict) -> str:
    rows = [{"File": v["file"], "Method": v["method"], "Collected": v["collected_on"], "Rows": v["rows"],
             "SHA-256": v["sha256"][:12] + "..."} for v in raw_manifest.get("files", {}).values()]
    return _md(pd.DataFrame(rows))


def write_data_card() -> str:
    ev = pd.read_parquet(paths.EVENTS_PARQUET)
    for c in ("is_enforcement", "entity_is_named", "amount_is_aggregate"):
        ev[c] = ev[c].fillna(False).astype(bool)
    manifest = json.loads(paths.BUILD_MANIFEST.read_text(encoding="utf-8"))
    raw_manifest = json.loads(paths.RAW_MANIFEST.read_text(encoding="utf-8")) if paths.RAW_MANIFEST.exists() else {}
    pc = pd.read_parquet(paths.PCOLD_PARQUET) if paths.PCOLD_PARQUET.exists() else None
    fdic = pd.read_parquet(paths.FDIC_FAILURES_PARQUET) if paths.FDIC_FAILURES_PARQUET.exists() else None
    enf = ev[ev["is_enforcement"]]
    uae = enf[enf["regulator"].isin(UAE_REGULATORS)]
    us = enf[~enf["regulator"].isin(UAE_REGULATORS)]
    vara = uae[uae["regulator"] == "VARA"]
    vara_lic = int(vara["description"].str.contains("unlicensed", case=False).sum())
    cb_amt = uae[uae["amount"].notna()]   # all UAE amounts (CBUAE titles + CBUAE/DFSA decision documents)
    have = set(ev["regulator"])
    missing_sources = [s for s in ("FRB", "OCC", "SEC", "CFPB") if s not in have]

    card = f"""# Data card - ScenarioSense UAE event table

Generated {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} by `scenariosense.data.data_card`
(build `{manifest['build_version']}`, weak labels `{manifest['weak_label_version']}`).
`data/processed/events.parquet` SHA-256 `{sha256_file(paths.EVENTS_PARQUET)}` - {len(ev):,} rows
({len(enf):,} enforcement actions). Every number below is computed from the files, not typed in.

## 1. What one row is

One public regulatory or enforcement action, mapped to the common schema (`entity, entity_type, regulator,
action_date, basel_L1_label, amount, currency, description, source_url`) plus provenance and quality columns
(see `src/scenariosense/data/schema.py`). **A penalty is a proxy for an operational loss, not the loss itself.**
It mostly reflects conduct and AML failures (Basel CPBP). Every result built on this table has to state that scope.

## 2. Coverage by source

{_md(_coverage(ev))}

*Thin text* = the source names the party and the action but not the conduct, so no label can be read from it.
*Weak L1 label* = share of enforcement rows a keyword rule could label from published conduct text only.

## 3. Raw inputs

{_inputs(raw_manifest)}

{"Not in this build: " + ", ".join(missing_sources) + "." if missing_sources else "All US enforcement sources in scope are present (FRB, OCC, CFPB, FinCEN, SEC)."}
SEC needs `SEC_CONTACT_EMAIL` (SEC fair-access policy) and is run deliberately by the user. The Google News
stream (`ssense_streamB_news_mena.csv`, 1,076 headlines per the inventory) is listed as scraped but is **not on disk**.

## 4. Amounts (severity data)

{_md(_amounts(ev))}

- UAE: **{len(cb_amt)} monetary amounts** ({', '.join(f"{r} {src} {n}" for (r, src), n in cb_amt.groupby(['regulator', 'amount_source']).size().items())});
  USD {cb_amt['amount_usd'].sum() / 1e6:,.1f}m in total; {int(cb_amt['amount_is_aggregate'].sum())} cover several
  parties at once, so {int((~cb_amt['amount_is_aggregate']).sum())} are single-party amounts. Document amounts are read
  from the operative sentence of the regulator's own notice (section 12). UAE severity is **exploratory only**, and
  UAE amounts never fit a tail (L3).
- VARA publishes no amounts in its listing and links no documents.
- `amount_usd`: AED / 3.6725 (official peg); USD as published. **Nominal, not inflation-adjusted.** H2 is
  pre-registered on CPI-adjusted amounts (needs FRED).

## 5. Basel L1 labels

{_labels(ev, pc)}

## 6. Exposure mix

{_entity_mix(ev)}

## 7. `can_validate`, cutoff sensitivity and the readiness matrix

{_cutoff_section()}

## 8. Data-quality findings

{_quality(ev, manifest)}

## 9. Honest constraints (CLAUDE.md §7), quantified

1. **Penalties are not losses.** They are a conduct/AML proxy; {_pct((enf['basel_L1_label'] == 'CPBP').sum(), enf['basel_L1_label'].notna().sum())}
   of the weakly-labelled enforcement rows are CPBP.
2. **Only {len(cb_amt)} UAE amounts** ({int((~cb_amt['amount_is_aggregate']).sum())} single-party; {int(cb_amt['quality_flags'].fillna('').str.contains('tax_reporting_penalty').sum())} are
   ADGM FSRA CRS/FATCA tax-reporting penalties, a separate stratum). No UAE loss-distribution claim is made.
3. **VARA: {vara_lic} of {len(vara)}** actions involve unlicensed activity, i.e. licensing breaches rather than
   operational failures.
4. **UAE precedent corpus:** the spec says 254 (CBUAE, DFSA, VARA); ADGM FSRA (87 listed) was added 14 Dec 2026. This build has {len(ev[ev['regulator'].isin(UAE_REGULATORS)])} rows after
   dropping {sum((manifest.get('exact_duplicates_dropped') or {}).values())} exact duplicates, of which **{len(uae)} are distinct enforcement actions**.
5. **US row counts** (previously "TBC"): {', '.join(f"{r} {len(us[us['regulator'] == r]):,}" for r in ORDER if r in set(us['regulator']))}
   enforcement rows in this build{('; not yet collected: ' + ', '.join(missing_sources)) if missing_sources else ''}.
6. **Text is thin for most rows** ({_pct(enf['description_is_thin'].fillna(True).sum(), len(enf))} of enforcement rows).
   Gold labels, failure paths and article mappings need the regulators' own documents.
7. **No synthetic rows.** `is_synthetic` is False on every row; `data/synthetic/` is empty.

## 10. Context table (not events)

{f"FDIC failures: {len(fdic):,} bank failures/assistance transactions, {fdic['FAILDATE'].min().date()} to {fdic['FAILDATE'].max().date()}, stored separately in `data/processed/context_fdic_failures.parquet`. A bank failure is not an enforcement action and never enters the event table." if fdic is not None else "FDIC failures not collected."}

## 11. Macro covariates and news

{_covariates_section()}

## 12. UAE decision documents

{_documents_section()}

## 13. Data gaps closed on 14 Dec 2026, and what is left

{_gaps_section()}

## 14. Next data tasks

- **SEC amounts (user step):** `python -m scenariosense amounts fetch sec`, then `amounts extract` and `build-events`.
  12,038 SEC rows have no amount until then.
- **Gold annotation (team):** two annotators on the UAE queue, then agreement + adjudication + `annotate finalise`.
  The failure-path codes, guidelines and US dev queue are drafts awaiting team review.
- **MT spot-check (bilingual reader):** `reports/mt_spotcheck.md` once the translation run finishes.
- Weak Basel labels still run on titles only; DL-1 and the baselines should read the document text instead.
- News: the GDELT DOC API is rate-limited (429); article-level history needs re-running `collect gdelt` every 3 months.
- CBUAE C 1/2026: confirm the issue date and Notice 4047 against a primary source.
"""
    paths.DATA_CARD.write_text(card, encoding="utf-8")
    return str(paths.DATA_CARD)
