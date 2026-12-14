# UAE decision-document pass — pilot result and hand-check (14 Dec 2026)

Spec: `config/document_pass.yaml` v1, written before the pilot ran. Code: `src/scenariosense/data/documents.py`.
Machine-readable pilot record: `data/processed/document_pilot.json` (written once; the code refuses to overwrite it).

## 1. Pre-registered go/no-go — result: **NO-GO**

| | value |
|---|---|
| Documents (simple random sample of distinct DFSA notice URLs, seed 42) | 20 |
| Downloaded | 20 / 20 |
| **Amount yield (primary)** | **6 / 20 = 0.30** (rule: GO if ≥ 0.50) |
| Amount yield, fine-type categories | 6 / 16 = 0.375 |
| Text yield (≥ 500 characters) | 10 / 20 = 0.50 |

Under the 1 Dec 2026 plan (Data Requirements §12.5) a NO-GO means the UAE part is presented as a **precedent library
plus a small-sample check**, not a larger UAE test set. That verdict stands.

**Hand-check of the pilot (by reading each document):**
- **Precision:** 6 / 6. Each amount is the "has decided to impose … a fine of" figure, not a calculation step.
- **Notices with a text layer (10):**
  - 7 impose money. 6 were found; 1 (a 2008 Enforceable Undertaking: "undertakes to pay a sum of US$5000") was
    missed.
  - 3 impose none (a prohibition, a public statement, and an undertaking with no payment to the DFSA). Their
    empty result is correct.
- **Scanned notices (10):** these have no text layer, so the pre-registered method (no OCR) could not read them. OCR
  later showed that several contain penalties.

## 2. What changed after the pilot (post hoc — not used for the verdict)

| Change | Why (found in) |
|---|---|
| OCR (RapidOCR, offline) for PDFs with < 500 characters of text layer; cached in `data/processed/document_text/` | 41 of 138 DFSA notices are scans (mostly 2007–2015) |
| Rule `undertakes_to_pay` | 2008–2010 Enforceable Undertakings |
| Rule `cbuae_bare_amount` (CBUAE only, currency AED) | Since 2025 CBUAE prints the new dirham symbol, which the PDF text layer drops ("a financial sanction of 10,700,000") |
| Skip counterfactual / calculation sentences ("would have imposed", "appropriately reflects", "Step 2") | Arora (was 187,500; imposed 87,500), Sheikh, Al Ramz |
| OCR digit repair inside numbers (o→0, l→1) and no truncation at glued text | "50,0o0" read as 50; "US$70,000payable" read as 70 |
| Amounts < 1,000 withheld and flagged (never guessed) | Kuwait Turkish: garbled text layer gave "1" |

The final pipeline, run post hoc on the same 20 pilot notices, finds 8 / 20 = **0.40** — still NO-GO.

## 3. Full pass (all UAE documents with a link)

| | DFSA | CBUAE |
|---|---|---|
| Rows / distinct documents | 147 / 138 | 61 / 61 |
| Downloaded | 138 / 138 | 61 / 61 |
| Readable text (≥ 500 chars) | 136 (41 via OCR) | 61 |
| Documents with an imposed amount | 69 (USD) | 28 (AED) |
| … of which carry no review flag | 65 | 23 |

The scraped tables held **13** UAE amounts (CBUAE titles only). The pass recovers **97** documents with an amount,
each stored with its operative sentence as evidence.

**Checks:**
- **CBUAE titles:** for the 13 press releases whose title states an amount, the PDF amount equals the title amount in
  13 / 13 cases (the check pre-specified in the spec).
- **All other amounts:** every amount (69 DFSA + 15 CBUAE without a title figure) was read against its evidence
  sentence on 14 Dec 2026. Errors found were fixed by the rule changes above, not by editing values.

**Review flags** (column `review_flags`; a human decides before an amount is used):

| Flag | Count | Meaning |
|---|---|---|
| `suspended_penalty` | 2 (Rasmala, Kuwait Turkish) | payable only if a condition is breached |
| `per_entity_amount` | 1 (CBUAE Hawala release) | AED 50,000 *on each* of six providers, one doubled |
| `multiple_entities_total` | 4 (CBUAE) | one total across 2–6 firms; not a per-firm severity |
| `appeal_or_review_decision` | 9 (DFSA FMT/RAC) | an appeal decision quoting the original notice's amount |
| `same_action_other_document` | Equitativa | the same USD 210,000 in an Enforceable Undertaking and a Decision Notice |
| `garbled_text_layer` | 3 | broken font mapping; text unreliable |
| `ocr_text` | 7 DFSA amounts | read from OCR; all 7 hand-checked |
| `date_conflict` | 1 | the AED 200 million press release: PDF says **30 Oct 2016**, website says **30 Oct 2026** — unresolved |

## 4. What this does and does not change

- **Annotation:** gold annotators can now read what each UAE action was about. 197 of 199 documents have usable
  text, and the 26 Nov "thin text" problem is solved for DFSA and CBUAE.
- **Retrieval layer (L1):** this is the UAE precedent library that RAG retrieves from.
- **Severity (CLAUDE.md §7, L3):** amounts stay **test-only and exploratory**. They are penalties, a conduct/AML
  proxy for loss, in two currencies and two regimes. No UAE severity tail is fitted from them.
- **The pilot was NO-GO:** the protocol says to present UAE as a precedent library plus a small-sample check.
  Whether ~88 unflagged amounts justify a larger UAE severity check is a team decision, recorded here and not taken
  by the code.
- **VARA was not covered:** the scraped VARA rows link no documents, which deviates from the 1 Dec plan.

## 5. Joined into the event table and the gold queue (14 Dec 2026)

`build-events` now reads `uae_documents.parquet`.

**Event table:**
- **UAE amounts:** 13 → **95**. That is 13 CBUAE title amounts (all 13 confirmed by their own PDF) plus 82 from
  documents: 14 CBUAE press releases and 68 DFSA notices. The 82 carry `amount_source = document`.
- **Amounts not carried, with the reason on the row** (`document_amount_not_carried(...)`):
  - a suspended penalty (Rasmala)
  - an appeal decision (Waterhouse)
  - a per-entity amount (Hawala)
  - the same action in another document (Equitativa undertaking)
  - an amount already carried on another row sharing the document (United Investment Bank 2013 undertaking; an
    anonymised 2007/2008 undertaking)
- **CBUAE links:** all 61 rows now point at their own press-release PDF (matched on title + date). This replaces
  the listing page and the mis-paired scraped link, which stays in `source_url_raw`.
- **Weak Basel labels:** not recomputed from document text.

**Gold queue:**
- New column `document_text_file`: 197 of 245 rows have one (57 CBUAE, 140 DFSA; VARA 0). Each file starts with
  its source URL and says when the text is OCR.
- Reference columns are refreshed from the event table. Annotation columns are never written: all 245 rows were
  verified identical before and after, and the refresh is idempotent.
