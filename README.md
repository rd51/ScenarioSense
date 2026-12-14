# ScenarioSense UAE — prototype

An LLM-augmented, scenario-based **operational-risk** decision-support system for UAE licensed financial
institutions, designed to carry over to the rest of the GCC. Course project for *AI in Finance (MAIB AI 217)*,
SP Jain School of Global Management.

`CLAUDE.md` is the single source of truth for scope, architecture and rules. `docs/` is read-only design
reference. This README only covers how to run what exists.

> **Status: Phase 1 (data layer) only.** The scaffold, data layer, P-COLD loader, GCC jurisdiction profiles and
> the locked pre-registration exist. Baselines, DL-1/2/3, RAG, agents, serving and the cockpit are **not built**.
> Their packages exist as placeholders that say so. Nothing in this repo produces a scenario card yet.

---

## Setup

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`--system-site-packages` reuses an existing global scientific stack (pandas, torch, …). If MLflow fails to
import with an OpenTelemetry error, align the OpenTelemetry packages inside the venv:
`.\.venv\Scripts\python.exe -m pip install "opentelemetry-sdk==1.45.2" "opentelemetry-proto==1.45.2"`.

Optional extras (later phases): `pip install -e ".[baselines]"`, `[dl]`, `[rag]`, `[agents]`, `[serve]`, `[pdf]`.

### Secrets

Settings load from **`secrets/.env`** (git-ignored) through a typed `Settings` object (`src/scenariosense/config.py`).

1. Copy `.env.example` to `secrets/.env`.
2. Fill in the values in `secrets/.env` only. Keep `.env.example` as a blank template: it is the file that would
   be committed.
3. Check with `python -m scenariosense check-env`. It reports set/missing and never prints a secret.

Put comments on their own line. `KEY=   # note` is read by python-dotenv as the value `# note`; the loader treats
that as missing. A command that needs a missing key fails with a message naming the key and its line in
`.env.example`.

| Needed for | Keys |
|---|---|
| Phase 1 (offline) | none |
| SEC collector | `SEC_CONTACT_EMAIL` (sent to sec.gov in the User-Agent, per SEC fair-access policy) |
| Macro covariates (later) | `FRED_API_KEY`, `EIA_API_KEY` |
| Agents (later) | `LOCAL_LLM_MODEL`, `DEVILS_ADVOCATE_MODEL` (must differ), optional provider keys |
| Evaluation of H5/H6 (later) | `LLM_TRAINING_CUTOFF` (also changes the UAE tier, see the data card §7) |

### Raw data locations

The hand-scraped CSVs (CBUAE, DFSA, VARA, FinCEN) and P-COLD are read from `RAW_SOURCE_DIR` and
`PCOLD_SOURCE_DIR` (defaults in `src/scenariosense/config.py`; blank in `secrets/.env` = default) and **copied** into `data/raw/` and `data/external/pcold/`.
Nothing is moved or modified at the source. `data/raw/MANIFEST.json` records the SHA-256 of every raw file.

---

## Commands

There is no `make` on a default Windows install, so every command is `python -m scenariosense …`
(the `Makefile` wraps the same commands for Linux/macOS). Add `-v` before the command for full tracebacks.

```powershell
.\.venv\Scripts\python.exe -m scenariosense phase1
```

runs the whole offline Phase-1 pipeline: import → normalise → P-COLD → annotation queue → data card → MLflow
data run. Individual steps:

| Command | Does |
|---|---|
| `check-env` | which settings are set (secrets hidden) |
| `import-raw [--force]` | copy hand-scraped CSVs + P-COLD into `data/` |
| `collect [fed occ fdic cfpb]` | US collectors (network). Fed and OCC use each site's own "download all" CSV export |
| `collect occ_links` | slow paged OCC scrape, only for per-row PDF links (the export has none). The server fails past page ~31, so this is recorded as partial |
| `collect sec [--refresh]` | SEC litigation releases. Only runs when named (sends `SEC_CONTACT_NAME` + `SEC_CONTACT_EMAIL` in the User-Agent). At most 8 requests/s; pages cached in `data/raw/sec/`; `--refresh` re-fetches |
| `collect macro` | FRED, EIA, Caldara–Iacoviello GPR, NY Fed recession probability, IMF WEO (series fixed in `config/covariates.yaml`; needs `FRED_API_KEY`, `EIA_API_KEY`) → `data/raw/macro_*.csv` |
| `collect gdelt [--refresh]` | GDELT DOC 2.0 news for the queries in `config/gdelt_queries.yaml` (last 3 months only; ≥ 6 s between requests, long backoff on HTTP 429); responses cached in `data/raw/news/gdelt/` |
| `build-events` | `data/raw/*` → `data/processed/events.parquet` (+ `.csv`, `build_manifest.json`) |
| `build-covariates` | `data/raw/macro_*.csv` → as-of panels `data/processed/covariates_{daily,monthly}.parquet` + `covariates_meta.json` (no value before it could have been known) |
| `documents index \| pilot \| run` | UAE decision documents (DFSA notices, CBUAE press releases) -> text + imposed amounts with evidence, `data/processed/uae_documents.parquet` (see `reports/document_pass_2026-12-14.md`) |
| `load-pcold` | P-COLD `train.xlsx` → `data/processed/pcold_train.parquet` |
| `data-card` | regenerate `data/data_card.md` from the data |
| `gcc [--cutoff YYYY-MM-DD]` | evaluate the jurisdiction profiles → readiness matrix |
| `prereg lock \| verify \| render \| amend --note "…"` | pre-registration (see below) |
| `check-models` | LLM training-cutoff registry (`config/llm_models.yaml`) and the startup gate for `LOCAL_LLM_MODEL` / `DEVILS_ADVOCATE_MODEL` |
| `phase1 [--collect]` | the full pipeline; `--collect` also runs fed/occ/fdic/cfpb first |

Tests: `.\.venv\Scripts\python.exe -m pytest`

Collectors send a generic academic User-Agent and stop on HTTP 401/403/429. They never retry around a block.
The X/social API is not used (dropped: paid).

---

## Layout

```
src/scenariosense/
  config.py  paths.py  repro.py  prompts.py  logging_utils.py  cli.py
  data/        S1: raw import, collectors, normaliser, schema, Basel weak labels, P-COLD, data card
  gcc/         jurisdiction profile model + readiness / can_validate evaluation
  eval/        pre-registration lock/verify/amend
  models/ rag/ agents/ orchestration/ serving/ observability/    placeholders, NOT BUILT
config/jurisdictions/   uae.yaml (reference, Tier A candidate) + 5 provisional GCC profiles
prereg/                 preregistration.yaml, LOCK.json, PREREGISTRATION.md
prompts/                versioned agent prompts (empty until the agent layer)
data/
  raw/                  copied/collected source files + MANIFEST.json     (git-ignored)
  processed/            events.parquet, pcold_train.parquet, …            (git-ignored)
  external/pcold/       P-COLD copy + PROVENANCE.md
  annotation/           uae_gold_queue.csv (blank, for two-annotator gold labels)
  synthetic/            synthetic data only (empty)
  data_card.md          generated
mlruns/                 MLflow SQLite store (mlflow.db) + artifacts       (git-ignored)
```

## What the data layer guarantees

- One row per regulatory action in a common schema. The 9 core fields come first: `entity, entity_type,
  regulator, action_date, basel_L1_label, amount, currency, description, source_url`. Provenance, quality and
  domain columns follow.
- Every row has an http(s) `source_url`, the raw file it came from and that file's SHA-256. The build refuses
  synthetic rows, blank provenance, unknown Basel codes and any label claiming to be gold.
- Basel labels on enforcement rows are **weak keyword labels** (`weak_keyword_v1`). They are for coverage
  statistics only. They are never DL-1 training targets on UAE rows and never test labels. UAE gold labels come
  from the two-annotator queue in `data/annotation/`.
- UAE rows (CBUAE, DFSA, VARA) are tagged `uae_retrieval_and_test`. They ground retrieval and form the test set,
  and never train a severity tail (CLAUDE.md §7, L3).
- Penalties are a loss **proxy** for conduct/AML events, not operational losses.

## Reproducibility

- `repro.seed_everything()` sets fixed seeds. MLflow logs from the first data build (`mlruns/mlflow.db`, experiment
  `scenariosense-data`).
- The build manifest records input hashes and the SHA-256 of `events.parquet`.
- Prompts are loaded by `prompts.load_prompt(agent, version)`, which returns the text with its SHA-256.
- **Pre-registration:** `prereg/preregistration.yaml` holds every hypothesis's metric, threshold and test.
  `prereg lock` writes its hash to `LOCK.json`. Evaluation code calls `require_locked()` and refuses to run on
  a modified file. `prereg amend` is allowed only while no MLflow run is tagged `ss.stage=evaluation`, and it
  requires a version bump and a reason.

## Evaluation harness (`src/scenariosense/eval/`)

Built 14 Dec 2026, before any baseline or model exists. Thresholds come from the locked pre-registration, not from
code.

| Module | What it does |
|---|---|
| `splits.py` | Rolling-origin annual folds; group-by-institution (suffix-normalised names); anonymised parties counted, not hidden; month-precision dates count only when the whole month is on the right side; post-cutoff test; RAG corpus mask (only earlier events, never the event itself); same-day batch sizes |
| `metrics.py` | H1 macro-F1 over gold classes + informativeness rule + ECE; H2 pinball loss, VaR exceedances; H3 dispersion index + Cameron-Trivedi; H4 JSD (base 2); H5 set recall, traceability, band coverage; H6 composite distance d, stability, ROC-AUC |
| `stats.py` | Paired percentile bootstrap (10,000, seed 42, optional strata), Holm step-down, Kupiec POF |
| `harness.py` | `open_protocol("real" \| "synthetic")` plus one `decide_H*` per hypothesis, applying its rule word for word |

**Guards in the harness:**
- **Real mode:**
  - needs the lock to match and the status to be `approved`;
  - refuses weak labels as test labels;
  - refuses pre-cutoff events in any LLM test;
  - refuses UAE rows in severity training.
- **Synthetic mode:** runs while the protocol is pending, but only on rows marked `is_synthetic`, and is never
  logged to MLflow. An `ss.stage=evaluation` run would freeze the protocol.
- **Bound phrases:** thresholds that exist only as prose in the YAML (e.g. "non-inferiority margin 10 percentage
  points") are listed in `BOUND_TEXT`. The harness refuses to start if an amendment removes them, so code and
  protocol cannot drift apart.

**Every outcome is reported, nulls included:** `supported | not_supported | not_testable | uninformative |
not_decided`.

## Classical baselines (`src/scenariosense/baselines/`)

Written 14 Dec 2026 and **not fitted on real data**: running them waits for team sign-off. Hyperparameters, grids
and seeds are fixed in `config/baselines.yaml`, whose SHA-256 is stored on every fit. A test checks the file
against the pre-registration's wording.

| Hypothesis | Baselines | Notes |
|---|---|---|
| H1 | TF-IDF (word 1-2 + char 2-5) + linear SVM, Complement NB | C / alpha picked on validation macro-F1. Translate-train: `fit` refuses Chinese text, so P-COLD must be machine-translated first |
| H2 | Unconditional GPD; GAM-GPD (xi constant, log sigma a spline/one-hot in covariates) | u = 90th percentile of the training fold; under 50 exceedances raises `InsufficientTailData`; refuses UAE rows (L3); `cpi_adjust` gives Dec-2025 USD |
| H3 | Homogeneous Poisson; log-linear non-homogeneous Poisson in monthly z(t) | Held-out log-likelihood split into per-event terms for the paired bootstrap; same-day batches collapse (primary) or jitter (sensitivity) |
| H4 | UAE-only mix (Laplace 1), US unweighted; the reweighted method | Weights p_UAE/p_US per sector, capped at 10; effective sample size and within-sector JSD reported |
| H1 | LLM zero-shot and few-shot (`llm_text.py`) | Prompts `h1_zero_shot/v1` and `h1_few_shot/v1`; k = 5 examples per class, seeded; unparseable replies are scored as wrong (`ABSTAIN`); few-shot examples found in the test set are refused |
| H5, H6a, H6c | Single-LLM card (`single_llm.py`) | Prompt `single_llm_card/v1`; one call, no retrieval, no evidence gate. It gets the C 1/2026 article index, which the model's training data predates. Its band and rating come from the LLM and are labelled `baseline_single_llm`; article ids outside the confirmed index are moved to `invalid_articles`. `seed=` reruns feed the H6a stability metric |

LLM calls go through `scenariosense.llm`:
- `OllamaClient` refuses any model that `config/llm_models.yaml` does not allow, and any model whose cutoff is later than the pre-registered one.
- Calls use temperature 0 and seed 42.
- Every call returns an `LLMCall` record: model, digest, options, prompt and message hashes, raw reply and latency. `write_calls_jsonl` appends these to a log.
- Prompts live in `prompts/<name>/<version>.md` and are hashed; `render()` refuses a missing or an extra value.
- The LLM baselines run through the harness's `check_data`: post-cutoff events only, and only synthetic rows until sign-off.
- Tests use `ScriptedLLM`, so no network and no model are needed.

**Not built yet:**
- the gradient-boosted GPD (gbex), an H2 comparator, before any DL-2 run;
- the expert checklist (written by the team) and "LLM + raw retrieval, no evidence gate", which needs the RAG layer;
- the Kind-2 logistic baseline.

## Open blockers (CLAUDE.md §11)

- **Resolved 13 Dec 2026 against the CBUAE Rulebook text:** data residency is Art. 8.9 only (Art. 17 is
  Enforcement & Sanctions); Art. 5 is Role of Senior Management; Art. 7 is Internal Control System. All 20 titles in
  `uae.yaml` are now read from the primary text. `ArticleIndex.require_mappable()` still refuses any article or
  topic marked unverified or blocked, for the other GCC profiles and for future edits.
- Non-UAE GCC profiles are **provisional** (regulator-landscape assessment). They are not data-verified, and the
  code derives Tier C/B for them, never A.
