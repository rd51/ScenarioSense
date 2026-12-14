# UAE gold annotation — guidelines v1 (draft for team review, 14 Dec 2026)

These labels are the **test set** for H1, H4 and H5. Every result the project reports on UAE data rests on them,
so the rules below are strict on purpose. The pre-registration (`global.gold_labels`) fixes the design:

- two annotators label every action independently;
- Cohen's kappa is reported per field;
- a third member adjudicates disagreements;
- the adjudicated label is gold.

## 1. Workflow

| Step | Who | Command |
|---|---|---|
| 1. Get your sheet | each annotator | `python -m scenariosense annotate export --annotator a1` (or `a2`) → `data/annotation/sheets/uae_a1.csv` |
| 2. Label | each annotator, alone | fill your own columns in Excel or similar; save as CSV (UTF-8) |
| 3. Hand back | each annotator | `python -m scenariosense annotate import --annotator a1 data/annotation/sheets/uae_a1.csv` |
| 4. Check | anyone | `python -m scenariosense annotate check` lists invalid codes and articles |
| 5. Agreement | anyone, once both finish | `python -m scenariosense annotate agreement` → kappa per field + `data/annotation/adjudication_needed.csv` |
| 6. Adjudicate | third member | fill `adjudicated_*` and `adjudicator` in `data/annotation/uae_gold_queue.csv` for the disputed rows only |
| 7. Gold | anyone | `python -m scenariosense annotate finalise` → `data/annotation/uae_gold.parquet` |

**Independence rules:**
- Do not open the other annotator's sheet, or the queue file, until step 5.
- Do not discuss individual actions with each other before then.
- The weak keyword labels are deliberately left out of your sheet. Don't look them up.
- Don't ask an LLM for a label. That would contaminate the test of the LLM pipeline.

## 2. What to read

- Read the regulator's own document: `document_text_file` (a plain-text copy) or `source_url`.
- The title and one-line description are not enough. Many titles name only the sanction.
- Record how much you read in `aX_document_read`:
  - `yes`: the whole decision;
  - `partial`: the findings section only, or a scan that was hard to read;
  - `no`: no document, so you labelled from the press release or listing text.
- VARA rows have no document text. Label them from the listing and mark `no`.

## 3. The three fields

### `aX_basel_L1`: one code
- Use one of `IF`, `EF`, `EPWS`, `CPBP`, `DPA`, `BDSF`, `EDPM` (Basel II Level-1 event types).
- Choose the event type of the **main failure the regulator sanctioned**.
- Rules for common cases:
  - AML/CFT, sanctions, licensing and other compliance failures towards clients or the market → `CPBP`.
  - Staff fraud or dishonesty → `IF`.
  - Late, wrong or missing reporting, or record-keeping failures, when that *is* the sanctioned failure → `EDPM`.
- If two types are equally central, pick the one the penalty is mainly for and write the other in notes.

### `aX_failure_paths`: one or more codes
- Use codes from `config/annotation/failure_paths_v1.yaml` (FP01–FP20, FP99), separated by `;`, e.g. `FP02; FP03; FP06`.
- Tag **every mechanism the document establishes as a finding**. Leave out allegations it drops or mentions only in passing.
- Use a specific code before a general one: write `FP03`, not `FP07`, for a transaction-monitoring failure. Add `FP07` only when the document also finds wider control weaknesses.
- `FP99` needs a description in notes.

### `aX_c1_2026_articles`: one or more article ids
- Use ids from CBUAE C 1/2026, e.g. `7`, `8.9`, `15.2.1`, separated by `;`. The index with titles is in `config/jurisdictions/uae.yaml`.
- Most actions pre-date C 1/2026, which has been in force since 14 Sep 2026. The question is *which current article governs this failure*, not which article was breached.
- Do **not** tag Art. 17 (Enforcement & Sanctions). It is the power to sanction, not a failure.
- Use an article-level id unless a specific clause clearly fits. Scoring compares at article level.
- If no C 1/2026 article governs the failure (e.g. pure market abuse at a DFSA firm), leave the field empty and write "no C 1/2026 article" in notes. An empty set is a valid label.

### `aX_notes`
- Write anything uncertain here: a second plausible L1, an unreadable scan, a document that doesn't match the row.

## 4. Adjudication

- The adjudicator reads the document, both annotators' labels and their notes, and enters a final value **only for the disputed fields**.
- Fields the two annotators agree on become gold automatically.
- Put your initials in `adjudicator`.

## 5. What is reported

`annotate agreement` reports:
- for Basel L1: Cohen's kappa and raw agreement;
- for failure paths and articles: mean Jaccard and the mean of per-code kappas.

These are reported as they come out, however low. If kappa on a field is poor, that is a finding about how hard the task is, and it goes into the paper.
