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
| `collect adgm` | ADGM FSRA enforcement notices (87 on 14 Dec 2026), via the register page's own pagination → `data/raw/adgm_fsra_regulatory_actions.csv`; refuses if the row count differs from the register's total |
| `collect gdelt_bulk --start YYYY-MM-DD --end YYYY-MM-DD` | GDELT 1.0 daily Events bulk files (no key, no rate limit) → GCC country-day aggregates by DATEADDED in `data/raw/news_gdelt_events_daily.csv`; resumable, checkpoints every 30 days |
| `amounts fetch [fincen cfpb sec]` / `amounts extract` | US civil-penalty amounts from the regulators' own documents (rules and post-hoc changes in `config/us_amounts.yaml`) → `data/processed/us_amounts.parquet` + `reports/us_amounts_handcheck.md`. `sec` uses the SEC fair-access User-Agent with your contact details, so run it yourself |
| `translate pcold [--limit N]` | P-COLD Chinese → English with the pinned MT model (Helsinki-NLP/opus-mt-zh-en @ cf109095, CPU, beam 4); resumable cache; writes `data/processed/pcold_translated.parquet` + `reports/mt_spotcheck.md` when complete |
| `annotate export\|import\|check\|agreement\|finalise --annotator a1\|a2 --set uae\|us_dev` / `annotate build-us-dev` | gold-labelling kit (see `data/annotation/GUIDELINES.md`) |
| `build-events` | `data/raw/*` → `data/processed/events.parquet` (+ `.csv`, `build_manifest.json`) |
| `build-covariates` | `data/raw/macro_*.csv` → as-of panels `data/processed/covariates_{daily,monthly}.parquet` + `covariates_meta.json` (no value before it could have been known) |
| `documents index \| pilot \| run` | UAE decision documents (DFSA notices, CBUAE press releases, ADGM FSRA notices) -> text + imposed amounts with evidence, `data/processed/uae_documents.parquet` (see `reports/document_pass_2026-12-14.md`) |
| `load-pcold` | P-COLD `train.xlsx` → `data/processed/pcold_train.parquet` |
| `data-card` | regenerate `data/data_card.md` from the data |
| `gcc [--cutoff YYYY-MM-DD]` | evaluate the jurisdiction profiles → readiness matrix |
| `prereg lock \| verify \| render \| amend --note "…"` | pre-registration (see below) |
| `check-models` | LLM training-cutoff registry (`config/llm_models.yaml`) and the startup gate for `LOCAL_LLM_MODEL` / `DEVILS_ADVOCATE_MODEL` |
| `dl1 download \| info \| preflight \| train [--limit N --epochs E --smoke --no-mlflow --force]` | DL-1 XLM-R classifier (see below) |
| `dl2 frame \| smoke` | DL-2: describe the shared H2 severity frame, or fit on simulated data |
| `dl3 frame \| smoke` | DL-3: describe the shared H3 event sequence, or fit on simulated data |
| `kind2 frame \| smoke` | Kind-2 early warning: describe the real panel, or backtest on simulated data |
| `overdispersion [--real]` | H3 prerequisite: simulated demo, or the real run once the pre-registration is approved |
| `h1-eval status \| run [--dl1 RUN_DIR]` | H1: DL-1 vs its four baselines. `status` lists what a real run still waits for; `run` needs the approved pre-registration |
| `h2-eval status \| run` | H2: DL-2 vs unconditional GPD, GAM-GPD and gbex on rolling-origin folds. `status` lists what a real run still waits for; `run` needs the approved pre-registration |
| `h3-eval status \| run` | H3: DL-3 vs homogeneous and non-homogeneous Poisson at annual origins. `status` lists what a real run still waits for; `run` needs the approved pre-registration |
| `kind2-eval status \| run` | Kind-2 (auxiliary, not a hypothesis): the early-warning backtest against its baseline and the trivial policies. `status` lists what a real run still waits for; `run` needs the approved pre-registration |
| `h4-eval status \| run` | H4: the reweighted US mix vs UAE-only and the un-weighted US mix. `status` lists what a real run still waits for; `run` needs the approved pre-registration |
| `h5-eval status \| cards \| run [--dl1 DIR]` | H5: ScenarioSense cards vs the checklist, single LLM and LLM + raw retrieval. `status` lists what a real run still waits for; `cards` runs all four systems on the held-out events and writes the blinded sheet; `run` scores the annotated sheet. `cards` and `run` need the approved pre-registration |
| `h6-eval status \| run` | H6a/b/c: the agent debate vs the single-LLM comparators, and the commutator vs agreement-only. `status` lists what a real run still waits for; `run` needs the approved pre-registration and the integrated S4 layer |
| `checklist validate [--strict] \| freeze \| status` | H5 expert checklist: check the team's file, freeze it (lock + SHA-256), show its state |
| `rag download \| build \| info \| search "…" [--as-of D --exclude EVENT --collection C --k N]` | S3 retrieval index and search (see below) |
| `serve api \| cockpit [--port N --api URL]` | S6 API (FastAPI) or committee cockpit (Gradio) |
| `schedule run \| due \| status [--only JOB]` | S6 live-data jobs (for cron / Task Scheduler) |
| `audit verify \| anchor \| trace SUBJECT \| lineage HASH [--log NAME]` | S5 hash-chained audit log (see below) |
| `card EVENT_ID [--as-of D --dl1 RUN_DIR]` | S3 evidence-gated scenario card for one event |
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
- UAE rows (CBUAE, DFSA, VARA, ADGM FSRA) are tagged `uae_retrieval_and_test`. They ground retrieval and form the test set,
  and never train a severity tail (CLAUDE.md §7, L3).
- Penalties are a loss **proxy** for conduct/AML events, not operational losses.
- Amounts read from documents carry the sentence they came from. FSRA amounts were read with post-hoc FSRA-only rules
  and every one was hand-checked. 49 of them are CRS/FATCA tax-reporting penalties (flag `tax_reporting_penalty`),
  which are a separate stratum. A document that names several distinct penalties gets a flag, not an amount.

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
| H2 | Unconditional GPD; GAM-GPD (xi constant, log sigma a spline/one-hot in covariates); gbex (sigma and xi boosted regression trees, Velthoen et al. 2023 - see below) | u = 90th percentile of the training fold; under 50 exceedances raises `InsufficientTailData`; refuses UAE rows (L3); `cpi_adjust` gives Dec-2025 USD |
| H3 | Homogeneous Poisson; log-linear non-homogeneous Poisson in monthly z(t) | Held-out log-likelihood split into per-event terms for the paired bootstrap; same-day batches collapse (primary) or jitter (sensitivity) |
| H4 | UAE-only mix (Laplace 1), US unweighted; the reweighted method | Weights p_UAE/p_US per sector, capped at 10; effective sample size and within-sector JSD reported |
| H1 | LLM zero-shot and few-shot (`llm_text.py`) | Prompts `h1_zero_shot/v1` and `h1_few_shot/v1`; k = 5 examples per class, seeded; unparseable replies are scored as wrong (`ABSTAIN`); few-shot examples found in the test set are refused |
| H5, H6a, H6c | Single-LLM card (`single_llm.py`) | Prompt `single_llm_card/v1`; one call, no retrieval, no evidence gate. It gets the C 1/2026 article index, which the model's training data predates. Its band and rating come from the LLM and are labelled `baseline_single_llm`; article ids outside the confirmed index are moved to `invalid_articles`. `seed=` reruns feed the H6a stability metric |
| H5, H6a | LLM + raw retrieval, no evidence gate (`raw_retrieval.py`) | Prompt `raw_retrieval_card/v1` = the single-LLM prompt plus the sources the S3 card is offered. It uses the same model, options, schema and parser as the single-LLM card, so the two differ only by retrieval. It uses the same retrieval code (`rag.card.retrieve`), `config/card.yaml` settings and time guard as the S3 card (precedents dated before the card date; the assessed event excluded), so it differs from ScenarioSense by the gate. Nothing is gated, and its band and rating come from the LLM, labelled `baseline_llm_raw_retrieval`. A citation diagnostic records which cited sources were actually offered, for the traceability annotators; it removes nothing |

LLM calls go through `scenariosense.llm`:
- `OllamaClient` refuses any model that `config/llm_models.yaml` does not allow, and any model whose cutoff is later than the pre-registered one.
- Calls use temperature 0 and seed 42.
- Every call returns an `LLMCall` record: model, digest, options, prompt and message hashes, raw reply and latency. `write_calls_jsonl` appends these to a log.
- Prompts live in `prompts/<name>/<version>.md` and are hashed; `render()` refuses a missing or an extra value.
- The LLM baselines run through the harness's `check_data`: post-cutoff events only, and only synthetic rows until sign-off.
- Tests use `ScriptedLLM`, so no network and no model are needed.

**Not built yet:**
- the expert checklist's CONTENT: the code is built (see below); the team has to write the entries.

(The gbex H2 comparator is now in `baselines/tail.py`; the Kind-2 logistic baseline is in `models/kind2.py`.)

## DL-1 event classifier (`src/scenariosense/models/dl1.py`)

XLM-R base (pinned: `FacebookAI/xlm-roberta-base` @ `e73636d4`, MIT) with one linear layer on the `<s>` state,
trained with the pre-registered class-weighted cross-entropy (w_c = N / (K·N_c), capped at 10). Every setting is in
`config/dl1.yaml`, written before any training run; each run records that file's SHA-256.

- **Reads Chinese natively.** P-COLD trains DL-1 untranslated. Only the lexical baselines need the MT translation.
- **Training guards.** Rows with weak keyword labels and UAE rows (the H1 test set) are refused.
- **US dev gold is not used yet.** It hasn't been annotated, and the pre-registration also names it as the H1
  fallback test set (held-out years). Its year split is a team decision that must come first.
- **Selection.** The best epoch is chosen by validation macro-F1 on P-COLD's seeded 85/15 split. The model is then
  refit on train + validation, as the lexical baselines are. The validation split has 1–4 items in four classes, so
  this number is noisy, and it is not an H1 result.
- **Long texts.** At prediction time, texts are read in overlapping windows and the class probabilities are averaged.
- **CPU only.** The build machine's GPU (2 GB MX550) can't hold XLM-R base plus the optimiser state. The word
  embeddings (192M of 278M parameters) are frozen; they are not tuned and are not saved.
  Each 16-item step is accumulated from micro-batches of 4. The loss is weighted so the step equals one 16-item
  batch (a test checks this), while activation memory drops about 4×.
- **Cost.** About 1.4 s per item per epoch on this machine: roughly 3 h for selection (6 epochs on 1,104 items),
  plus up to 3 h for the refit.
- **Outputs.** Each run writes `artifacts/dl1/<run>/` (git-ignored): `weights.safetensors` (trained parameters
  only, hash-checked on load) and `meta.json` (config hash, model revision, data hashes, class weights, epoch
  history). The MLflow experiment `scenariosense-dl1` is tagged `ss.stage=training`.
- **Long-run safety (config v1.3).**
  - Every epoch saves the full training state to `artifacts/dl1/_checkpoints/`: weights, optimiser, scheduler and
    random-number states.
  - Running the same command again resumes from the last completed epoch, and the result equals an uninterrupted
    run (a test checks this).
  - A checkpoint from a different config, data, phase or epoch count is refused, never silently discarded.
  - Checkpoints are deleted once the run is saved.
- **Preflight.** A full run first checks the pinned checkpoint, the training data, free RAM (at least 4 GB) and
  that no other heavy `scenariosense` job is running, such as the translation. It also estimates the wall time
  from the latest smoke run. `--force` overrides the check, and this is recorded in `meta.json`.

```powershell
.\.venv\Scripts\python.exe -m scenariosense dl1 download
.\.venv\Scripts\python.exe -m scenariosense dl1 train --limit 64 --epochs 1 --smoke
.\.venv\Scripts\python.exe -m scenariosense dl1 preflight
.\.venv\Scripts\python.exe -m scenariosense dl1 train
```

The first command fetches the pinned checkpoint. The second is a smoke run, tagged as such and never a result. The
third checks the machine, and the fourth is the full run. `--epochs` is refused on full runs.

## H1 evaluation: DL-1 against its baselines (`eval/h1.py`, `config/h1_eval.yaml`)

The decision is the pre-registered one, `harness.decide_h1`:
- **Metric:** macro-F1 over the gold classes.
- **Test:** one-sided 95% paired bootstrap of DL-1 minus the best baseline, with delta 0.03.
- **Informativeness:** fewer than 3 classes with at least 5 events makes the UAE result UNINFORMATIVE.

The runner assembles what the decision needs:
- **Test set:** the UAE gold labels, with the same input for every system. The title is the action's
  description; the text is the decision document when it has at least 500 characters, otherwise the description.
- **Five systems:**
  - DL-1: the latest full run for the current config; smoke runs are refused.
  - TF-IDF+SVM and Complement NB, trained on the pinned MT translation of P-COLD.
  - LLM zero-shot and few-shot.
- **The LLM cutoff:** the pre-registered cutoff covers every LLM that sees held-out events, so the two LLMs only
  classify events dated after 2024-08-31. H1 compares DL-1 with the *best of all four* baselines, so the primary
  comparison runs on the post-cutoff subset: the only set on which all five may run. DL-1 against the two lexical
  baselines on the full UAE set is reported as descriptive only. This is a **team decision** that needs a
  pre-registration amendment (`config/h1_eval.yaml` `llm_cutoff_scope`).
- **Secondary metrics:** per-class F1 and accuracy for every system. ECE comes from DL-1's class probabilities
  and the LLMs' stated confidence; SVM and Complement NB give no calibrated probabilities, which is reported as
  not available.
- **Fallback:** if the UAE result is UNINFORMATIVE, the US dev fallback needs held-out years the team has not
  fixed yet, so it is reported NOT RUNNABLE and never improvised.

```powershell
.\.venv\Scripts\python.exe -m scenariosense h1-eval status
```

`status` lists what a real run still waits for. Today that is the UAE gold labels, a full DL-1 run, the complete
translation, the sign-off, and the two team decisions. `h1-eval run` goes through `open_protocol("real")`. It saves
`reports/h1_result.json` and logs the decision as an MLflow evaluation run, which freezes the protocol.

## H2 evaluation: DL-2 against its tail comparators (`eval/h2.py`, `config/h2_eval.yaml`)

The decision is the pre-registered one, `harness.decide_h2`:
- **Metric:** relative pinball-loss improvement at τ = 0.99 against the best comparator.
- **Test:** the 95% bootstrap CI lower bound, stratified by fold, must be above 0, and the Kupiec test at 99% must
  not reject. Both are computed on the pooled held-out folds.
- **Fold rule:** folds with fewer than 50 training exceedances are excluded as "insufficient tail data".

The runner assembles what the decision needs:
- **Folds:** annual rolling origins with group-by-institution. An institution with events in a test year loses its
  events from that fold's training data.
- **Same footing for all four models:** DL-2, unconditional GPD, GAM-GPD and gbex are fitted on the same training
  fold, at the same threshold (the fold's own 90th percentile).
- **Same covariates:** the comparators see DL-2's covariates with DL-2's missing-value rule (the fold median plus
  a missing indicator). The GAM's splines cannot take a missing value.
- **Failures are reported:** a fit that fails is reported with its error, and its fold leaves the comparison.
- **Sensitivity:** the 85th and 95th percentile thresholds are run as sensitivity checks, never decisive.

A real run also needs DL-1's predictions for the "Basel L1 (DL-1 predicted)" covariate. US decision documents are
not stored as text, so DL-1 reads each event's published description. That input is a **team decision** in the
config. The UAE amounts' descriptive line (prereg H2 `uae`) is not built yet.

```powershell
.\.venv\Scripts\python.exe -m scenariosense h2-eval status
```

## H3 evaluation: DL-3 against the Poisson baselines (`eval/h3.py`, `config/h3_eval.yaml`)

The decision is the pre-registered one, `harness.decide_h3`:
- **Metric:** the per-event held-out log-likelihood difference, DL-3 minus the best Poisson model.
- **Test:** the mean difference must be positive in at least 80% of origins, with a pooled bootstrap 95% CI lower
  bound above 0. The branching ratio must be below 1, with its CI upper bound below 1.
- **Prerequisite:** the overdispersion result is recorded with the decision. A real run refuses without it.

The runner assembles what the decision needs:
- **Origins:** annual. Every model is fitted on the events before 1 January and scored on the same events of the
  following year. Group-by-institution does not apply: the models see event times per regulator.
- **Baselines:** one homogeneous and one log-linear (in the same monthly z(t)) Poisson process per regulator, each
  from the regulator's first event, as DL-3 does.
- **Per-event terms:** the same pooled split for every model. Each event carries log λ at its time minus an equal
  share of the window's total compensator, so the terms sum to the window's log-likelihood.
- **Skipped origins are reported:** an origin DL-3 cannot be fitted at (too few events) is listed with the reason.
  Held-out events of a regulator with no training events are left out of every model and counted.
- **Ties:** same-day batches are primary; within-day jitter is a sensitivity run, never decisive.

Two choices are **PROPOSED** in the config for the team to agree: "best Poisson" is the Poisson model with the
higher pooled held-out log-likelihood, and the branching ratio comes from the DL-3 fit at the last origin (every
origin's ratio is reported). The exponential-kernel Hawkes comparator (prereg H3 secondary, non-binding) is not built.

```powershell
.\.venv\Scripts\python.exe -m scenariosense h3-eval status
```

## Kind-2 evaluation: the early warning against its baseline (`eval/kind2.py`, `config/kind2_eval.yaml`)

Kind-2 is **auxiliary, not a hypothesis** (prereg `kind2_early_warning`). The run decides nothing. It reports what
the backtest shows.

What the backtest does (`models.kind2.backtest`, unchanged):
- **Origins:** annual, trained only on origins whose 90-day label window has closed.
- **Threshold:** chosen to minimise 10 × missed + false alarms on a validation block.
- **Comparison:** ROC-AUC of the model against the logistic baseline on lagged counts, with a moving-block CI of the
  difference.

What the runner adds:
- **Gate:** real runs need the signed-off protocol. Synthetic runs take only flagged rows. UAE streams are refused.
- **Data cut:** label windows must close by the prereg data cut (26 Nov 2026). Later events are Kind-3 only, and
  the number dropped is reported.
- **Per-stream report:** AUC, cost and recall per regulator, plus the share of origins whose surge bar is 0. That
  share shows the config's known artifact: for a sparse stream, "surge" means "any event". A stream with fewer than
  10 positive test origins (PROPOSED) gets no AUC, and says why.
- **Alternative target:** `severe_penalty` is run beside the primary `surge` target, never instead of it.
- **Reading:** "leading indicators add signal" only if the AUC-difference CI lies above 0; "useful as an alarm" only
  if the model's expected cost beats the better of always-alarm and never-alarm.

```powershell
.\.venv\Scripts\python.exe -m scenariosense kind2-eval status
```

## H4 evaluation: reweighted transfer against its comparators (`eval/h4.py`, `config/h4_eval.yaml`)

The decision is the pre-registered one, `harness.decide_h4`:
- **Metric:** Jensen-Shannon divergence between each predicted Basel L1 mix and the realised mix of UAE gold events.
- **Test:** the reweighted mix's JSD minus each comparator's must have its whole 95% bootstrap CI below 0.
- **Mixes:** `baselines.mix` builds them, with the prereg's weights (Laplace 1, capped at 10).

The runner assembles the mixes at an origin with no look-ahead:
- **US side:** US events, and the UAE exposure (the sectors of UAE events), dated before the origin.
- **UAE-only:** the mix of UAE gold events before the origin.
- **Realised mix:** UAE gold events from the origin to the prereg data cut.

Reported beside the decision:
- the weights by sector, the sectors at the cap and the effective sample size;
- the **support gap:** UAE sectors with no US events, where the weights cannot move any mass;
- the transfer assumption, tested by within-sector JSD.

Three choices are open:
- **Team decision:** where the US Basel L1 labels come from, DL-1 predictions or the weak keyword labels. A real run
  refuses until it is set.
- **PROPOSED:** the UAE exposure source.
- **PROPOSED:** the deciding origin, 1 Jan 2024. Annual origins are descriptive.

On simulated data where the transfer assumption holds by construction, the decision flipped across seeds. H4 has
limited power at UAE sample sizes, so a real null may mean low power rather than a failed transfer. It is reported
that way.

```powershell
.\.venv\Scripts\python.exe -m scenariosense h4-eval status
```

## H5 evaluation: ScenarioSense cards against the three comparators (`eval/h5.py`, `config/h5_eval.yaml`)

The decision is the pre-registered one, `harness.decide_h5`:
- **Precondition:** at least 30 held-out UAE gold events after the LLM cutoff, otherwise NOT TESTABLE.
- **Metrics:** completeness, traceability and regulatory fit, each by a one-sided paired bootstrap, Holm-corrected
  across the three.
- **Calibration:** non-inferiority on the 90% severity band, NOT ASSESSABLE below 10 events with amounts.

The runner turns each system's cards into the per-event scores the decision needs:
- **One record per card:** `normalise` reads a ScenarioSense card, a checklist card or an LLM baseline card into
  one form: failure-path statements, articles, claims with their cited source, and the severity band.
- **Blinded annotation:** the comparators write failure paths as free text, while the gold labels are codes. So
  every system's failure-path statements are coded by an annotator who cannot see which system wrote them, and
  every sourced claim is rated supported or not. The row-to-system key is git-ignored. A claim that cites no source
  is unsupported without annotation.
- **Scores:**
  - completeness = recall of the gold failure-path codes;
  - regulatory fit = recall of the gold C 1/2026 articles, at article level;
  - traceability = the supported share of a card's claims;
  - calibration = band coverage on events with a published amount.

Rules marked PROPOSED in the config, for the team to agree:
- the checklist is left out of traceability, because it makes no sourced claims;
- a missing card scores 0;
- a missing band counts as a miss.

**Card generation** (`eval/h5_cards.py`, `h5-eval cards`) runs all four systems on the same held-out events:
- **Same inputs:** every system reads the same trigger text with the same card date. DL-1 gives the event type for
  the ScenarioSense card and the checklist.
- **Outputs:**
  - the normalised records;
  - every card as produced, for audit;
  - the blinded sheet.
- **Next step:** after the sheet is annotated, `h5-eval run` scores it.

What a real run still needs:
- a **team decision** on which ScenarioSense card H5 scores. The S3 card is wired now; the S4 Arbiter card would
  need its own wiring.
- **DL-2's band for UAE triggers.** The S3 card generator takes a `band_predict` hook that only accepts a band
  naming a DL-2 model. How a UAE trigger maps to DL-2's US covariates is a team decision. Until then the card shows
  no band, and calibration counts that as a miss.

```powershell
.\.venv\Scripts\python.exe -m scenariosense h5-eval status
```

## H6 evaluation: the agent debate (`eval/h6.py`, `config/h6_eval.yaml`)

The runner **consumes** debate outputs in the shape of `contracts/S4_interface.md`. It never runs the agents: S4
is Aishwarya's package. The d, δ, agreement-only and fragility calculations come from `eval/convergence.py`, the
same code the debate uses.

- **H6a** compares the 7-agent debate with the single LLM and the LLM without the evidence gate, using
  `harness.decide_h6a`.
  - **Completeness:** failure-path recall as in H5, through the same blinded coding. PROPOSED: scored on the
    seed-42 rerun only, so the annotation load isn't multiplied by 5.
  - **Stability:** 1 minus the mean pairwise d over the 5 reruns (seeds 42–46). An event with fewer than 5 reruns
    isn't scored, and is counted.
- **H6b:** the terminal δ against the agreement-only score on 60 cases, using `decide_h6b`.
  - δ is the last round's commutator estimates, combined (PROPOSED: the maximum). Agreement is taken over the last
    round's sensor views.
  - The injection protocol must exist as a file, and every case must carry its hash; otherwise the run refuses.
  - The reversed-order fragility label is a secondary, descriptive analysis.
- **H6c:** with the same metrics, 3 agents must beat the single LLM and 7 agents must beat 3, using `decide_h6c`.

Every result notes that d is a **lower bound**: until DL-2 and DL-3 put a band and a rating on every card, d
compares only event type and articles.

A real run waits for three things:
- the integrated S4 layer;
- the open decisions in contract section 4;
- the hashed H6b injection protocol.

```powershell
.\.venv\Scripts\python.exe -m scenariosense h6-eval status
```

## H5 comparator: the expert checklist (`baselines/checklist.py`, `config/checklist/expert_checklist_v1.yaml`)

The pre-registration says the checklist is written by the team before anyone sees post-cutoff test events, and is
versioned and hashed. So the code provides the frame, and **the content is the team's**:
`expert_checklist_v1.yaml` ships as a **blank template**. It has the seven Basel L1 types and their Basel II
Annex 9 L2 names, with every failure-path, article and question list empty.

**What the code does**
- **Validates** the checklist against the shared vocabularies: Basel L1 codes and names, the `failure_paths_v1`
  codes, and the confirmed C 1/2026 article index.
- **Freezes** it into a lock file holding its SHA-256, the authors and the freeze time. After that, any edit is
  refused and the next version needs a new file.
- **Applies** it to a trigger with no model and no numbers:
  - the event type's lists, plus those of any Level-2 sub-types (L2) the analyst picks, plus any keyword rules the
    trigger's text matches.
- **Records who chose the event type:** `analyst` or `dl1`. `gold` is refused, because it would hand the
  checklist the answer.

**What it does not produce.** A checklist card has no severity band and no rating, so H5 calibration is NOT
ASSESSABLE for this comparator. A real H5 run refuses a checklist that is not frozen or has been modified.

**Steps for the team**
1. Fill in the YAML, including authors and `written_on`, and set `status: team_written`.
2. Run `checklist validate --strict`.
3. Run `checklist freeze`, before anyone reads post-cutoff UAE events.

```powershell
.\.venv\Scripts\python.exe -m scenariosense checklist validate --strict
.\.venv\Scripts\python.exe -m scenariosense checklist freeze
.\.venv\Scripts\python.exe -m scenariosense checklist status
```

## H3 prerequisite: overdispersion (`eval/overdispersion.py`)

The pre-registration requires the overdispersion test to be run and reported before H3, whatever the result. For
each US regulator, on the same event sequence and macro panel as the H3 models, it reports:
- the dispersion index (variance / mean of the monthly counts);
- the Cameron–Trivedi test, against two means:
  - the sample mean — the pre-registration's literal test;
  - the fitted non-homogeneous Poisson mean — extra variance that the macro-driven rate already explains is not
    evidence of clustering;
- Holm-adjusted p-values across regulators.

**What it counts.** The primary unit is same-day batches, following H3's tie rule; raw events are the sensitivity.
Batching can only remove variance: on Poisson data, batches gave a dispersion index of 0.6–0.7 against about 1 for
raw events. So the primary unit is conservative.

**Tested on simulated data**
- It detects gamma-mixed counts.
- It does not flag Poisson counts.
- When the rate is driven by a macro covariate, the counts look overdispersed against the plain mean but not against
  the Poisson mean, so the covariate test does separate the two.

**When it runs on real events.** It runs only through the harness protocol. The synthetic mode refuses real events,
and `--real` needs the locked pre-registration with status `approved`. Synthetic results are never saved. Its
summary is what `decide_h3(overdispersion=...)` records.

```powershell
.\.venv\Scripts\python.exe -m scenariosense overdispersion
.\.venv\Scripts\python.exe -m scenariosense overdispersion --real
```

The first command is the simulated demo. The second refuses until the pre-registration is approved.

## gbex: the gradient-boosted GPD comparator (`baselines/tail.py`, `config/baselines.yaml` H2.gbex)

This is the third H2 comparator (Velthoen, Dombry, Cai & Engelke 2023). σ(x) and ξ(x) are each a sum of regression
trees.

**How it works**
- Boosting starts at the unconditional GPD fit.
- Each tree is fitted to the derivative of the GPD deviance; its leaf value is a Newton step clipped to ±1.
- σ and ξ have separate learning rates, depths and minimum leaf sizes, and each iteration uses a subsample.
- The number of trees is chosen by 5-fold cross-validated deviance.

**Checking against the paper.** The config marks every setting:
- **[V]** — read in the paper's own text.
- **[S]** — a default taken from a summary of the sections not read. These must be checked against the paper or
  the `gbex` package before the H2 run.

**Deviations from the paper, written in the config**
- **Threshold.** A constant threshold u, the same for all H2 comparators by the pre-registration. The paper uses a
  covariate-dependent intermediate quantile.
- **Tuning.** Depths and leaf sizes are fixed, not tuned.
- **Lower bound on σ.** The paper states none. σ is floored and every clip is counted in the fit report.

**Tested on simulated data**
- The likelihood matches scipy, and the derivatives match finite differences, including near ξ = 0.
- On a known conditional tail it beats the unconditional GPD on held-out pinball loss at τ = 0.99.
- With no covariate signal it stays within 25% of the classical tail.
- Its small learning rate shrinks effects: σ_B/σ_A came out 1.2 against a true 2.0.

## DL-2: neural conditional GPD tail (`models/dl2.py`, `config/dl2.yaml`)

Above the threshold u (the 90th percentile of each training fold, the same rule the H2 comparators use), a small
network outputs ξ(x) and σ(x) of a generalised Pareto tail.

- **Shape bounds.** ξ is bounded like the GAM-GPD comparator. The net outputs ξ and log ν with ν = σ(1+ξ), an
  orthogonal parametrisation.
- **Starts at the classical tail.** The output layer is initialised at the unconditional GPD fit, so training starts
  at the classical loss-distribution tail. The covariates must earn any departure from it.
- **Training.** Early stopping on the last 20% of exceedances by date; a 5-seed ensemble; quantiles are averaged.
- **Guards.** It refuses UAE events (L3) and synthetic rows. A fit without DL-1's predicted event type is flagged
  `incomplete_covariates`.
- **Tested on simulated data.** It recovers a known conditional tail: σ doubles for one regulator, and ξ rises with
  stress. When the covariates carry no signal, it stays within 25% of the classical tail.

**One data frame for all three H2 models.** DL-2, the unconditional GPD and the GAM-GPD use the same frame
(`severity_frame`). It holds CPI-adjusted US penalties, the covariates, and the macro state one month before each
action. Every exclusion is counted step by step. Today the frame has 2,341 penalties (OCC 1,883, FRB 349,
FinCEN 109); SEC is added once its amounts are extracted.

**Not run on real folds yet.** `config/dl2.yaml` → `before_any_real_run` lists what is missing:
- DL-1 predictions;
- team agreement on the **DECISION** items: whether CFPB is excluded (it is not in the pre-registered list),
  whether restitution is excluded, whether aggregate amounts are excluded, and which four FRED macro series to use
  (that last one needs an amendment);
- an approved pre-registration.

```powershell
.\.venv\Scripts\python.exe -m scenariosense dl2 frame
.\.venv\Scripts\python.exe -m scenariosense dl2 smoke
```

`dl2 frame` describes the H2 severity data. `dl2 smoke` is a fit on simulated data only.

## DL-3: Transformer Hawkes (`models/dl3.py`, `config/dl3.yaml`)

Each US regulator's enforcement stream is a point process:

λ_k(t) = μ_k(z(t)) + Σ_{t_i<t} n_i · p_ik · Σ_m π_m β_m e^(−β_m (t − t_i))

- **Background.** μ_k has the same log-linear form in the monthly macro state z(t) as the H3 non-homogeneous
  Poisson comparator.
- **Self-excitation.** A small Transformer reads each event and the 32 before it. It outputs n_i, the event's
  expected number of direct offspring, and p_i, the regulators those offspring land on.
- **The branching ratio comes from the model.** The kernel integrates to 1, so the branching ratio that H3's
  decision rule needs is a property of the fitted model: the spectral radius of the mean offspring matrix.
- **Exact likelihood.** The log-likelihood is exact over the whole history (log-cumsum-exp, analytic compensator);
  only the Transformer's view of the history is windowed.
- **Starting point and training.** Training starts next to a Poisson process. The classical parameters learn fast,
  and the Transformer's departures from them are early-stopped. Each member is then refit on the whole training
  window for the chosen number of epochs.

**Tested on simulated data** (a true branching ratio of 0.5):
- held-out log-likelihood beats a homogeneous Poisson process by 20–44 nats over 2,000 days, close to the
  true-parameter value;
- on pure Poisson data the branching ratio stays below 0.2;
- the likelihood pieces match a brute-force computation, including same-instant ties.

**Known bias.** Early stopping shrinks the branching ratio toward zero: 0.31–0.44 against a true 0.5. The proposed
bootstrap CI excludes parameter uncertainty and is too narrow. Both make "branching < 1" easier to pass. This is
written in the config and must be read alongside any H3 result.

**One sequence for all three H3 models.** DL-3 and both Poisson comparators read the same event sequence
(`event_sequence`, `z_panel`): 20,783 US enforcement events from Feb 1990, collapsed into 10,539 same-day batches
(SEC 5,629, OCC 3,016, FRB 1,453, CFPB 326, FinCEN 115). That is the pre-registered tie rule, with jitter as the
sensitivity.

**Not run on real folds yet.** `config/dl3.yaml` → `before_any_real_run` lists what is missing:
- the overdispersion prerequisite (built in `eval/overdispersion.py`; it runs on real events once the pre-registration is approved);
- team agreement on the **DECISION** items: the start date, coverage by first event, and the five macro series
  (that last one needs an amendment);
- the branching CI method;
- an approved pre-registration.

```powershell
.\.venv\Scripts\python.exe -m scenariosense dl3 frame
.\.venv\Scripts\python.exe -m scenariosense dl3 smoke
```

## Kind-2: early warning (`models/kind2.py`, `config/kind2.yaml`)

Kind-2 is an **auxiliary** model, not a hypothesis. It estimates the probability that an enforcement episode
starts in the next 90 days, given only what was known at the start of the day.

**What it predicts**
- The unit is a US regulator at a weekly origin.
- **Default target ("surge").** The regulator's 90-day count exceeds the 90th percentile of its own 90-day counts
  over the previous 5 years. That bar uses only past data.
- **Starts only.** Origins already inside a surge are dropped, so a positive means a surge is starting.
- **Alternative target.** A US-wide stream of penalties of at least $100M.
- **Open decision.** The pre-registration doesn't say what "an event starts" means, so the target needs team
  agreement.

**The two models**
- **Baseline** (as pre-registered): logistic regression on lagged event counts.
- **Model:** the same regression plus real-time leading indicators from the as-of daily panel.
- **Look-ahead guard.** Series that are revised later or dated after the fact (USREC, IMF) are refused.

**Backtest**
- One origin per year. Training uses only origins whose 90-day label window has closed.
- The alarm threshold minimises 10 × missed + false alarms on a 2-year validation block.
- Reported: ROC-AUC per origin and pooled, a block-bootstrap CI on the AUC gain, and cost and recall at the
  threshold. Results are also compared with the trivial always-alarm and never-alarm policies.

**Tested on simulated data**
- When a planted indicator leads events by 45 days, the model finds it: AUC 0.90 vs 0.80 for the baseline, and it
  beats both trivial policies.
- When the indicator carries no signal, the AUC-gain CI spans 0.
- Features never see day t itself; labels never see before t.

**Real panel** (`kind2 frame`): 5,698 regulator-weeks from 1995 to 2026, with a 7.8% base rate.
- **Known artifact.** For sparse streams the surge bar is 0, so "surge" just means "any event". For example, FinCEN
  has 120 events and 91 positive weeks. Report results per regulator.

**Not backtested on real data yet.** Waiting on the target definition, the leading-indicator list (needs an
amendment) and the pre-registration sign-off.

`score_now` gives each regulator's live probability, threshold and alarm, in the shape proposed in
`contracts/S4_interface.md` for the Macro-Geo and News agents. It is never a number on the card's band.

```powershell
.\.venv\Scripts\python.exe -m scenariosense kind2 frame
.\.venv\Scripts\python.exe -m scenariosense kind2 smoke
```

## S3 retrieval and the evidence gate (`src/scenariosense/rag/`)

Settings are in `config/rag.yaml`, written before the first index build; each index records that file's hash.

- **Corpus**, about 32,000 chunks. Each chunk carries its event id, its date and the date's precision, its source
  URL, the document hash and character offsets.
  - *UAE precedents:* 332 actions. The text is the regulator's own decision document when it has at least 500
    characters, otherwise the event description.
  - *US precedents:* one chunk per enforcement event description.
  - *CBUAE C 1/2026:* the Rulebook answers HTTP 403 to automated clients, so it is not fetched. The regulation enters
    as the verified article index from `uae.yaml`, labelled `regulation_index`. Save the Rulebook page into
    `data/raw/documents/CBUAE_RULEBOOK/` and the builder uses the full text instead.
- **Retrieval** is hybrid. Dense search uses pinned MiniLM embeddings (`all-MiniLM-L6-v2` @ `1110a243`, Apache-2.0)
  and is exact over every admissible chunk. A TF-IDF lexical channel catches article numbers and names. The two are
  fused by reciprocal rank, with at most 2 chunks per event. There is no FAISS or Chroma: at this size exact NumPy
  search takes milliseconds, and the time guard stays an exact mask.
- **Time guard** (pre-registered): for event *e* at card date *as_of*, a precedent is usable only if the last day
  its date can denote is before *as_of*. A month-precision date counts as the month's last day, and an undated
  precedent is never usable. *e* itself and every chunk from *e*'s source document are removed. Regulation chunks
  are always usable: C 1/2026 mapping asks which current article would govern. The guard runs before scoring.
- **Evidence gate** (`gate.py`). A claim passes only if all of these hold:
  - it cites an admissible chunk, or references a fitted-model output;
  - its quote appears verbatim in the cited chunk;
  - every number in it appears in that quote or matches the referenced model output;
  - any C 1/2026 article it names is confirmed in the article index.

  Failed claims are kept with their reasons, and `evidence_share` feeds the convergence check. The gate does not
  judge support: it reports a word-overlap score, and annotators verify support (H5 traceability).

```powershell
.\.venv\Scripts\python.exe -m scenariosense rag build
.\.venv\Scripts\python.exe -m scenariosense rag search "failure to monitor wire transfers" --as-of 2024-01-01 --collection uae_precedents
```

### The S3 scenario card (`rag/card.py`, `config/card.yaml`, `prompts/scenario_card/v1.md`)

Each card is built in three steps: **retrieve → generate → gate**.

1. **Retrieve.** Up to 6 UAE and 4 US precedents that pass the time guard, plus every confirmed C 1/2026 article.
2. **Generate.** One call to the sensor LLM. It returns:
   - the event type;
   - failure paths, using the controlled FP codes from `config/annotation/failure_paths_v1.yaml`;
   - control gaps;
   - article mappings;
   - assumptions.

   Every item carries a verbatim quote from each source it cites. The trigger text is itself a citable source,
   `TRIGGER`.
3. **Gate.** Each item goes through the evidence gate. Items that fail stay on the card under *Unsupported*, with
   the reasons. `evidence_share` is the fraction of items that passed.

The card states its limits:

- **No band, frequency or rating.** The LLM is never asked for amounts, frequencies or ratings (CLAUDE.md §2.5).
  Those come from DL-2/DL-3. Until those models exist, the card shows none and says why.
- **Event type.** It comes from DL-1 when a trained run is passed with `--dl1`. Otherwise it is the LLM's cited
  proposal, labelled as such.
- **Training cutoff.** Every card records whether its date falls after the LLM's documented training cutoff. A
  pre-cutoff card demonstrates the process; it is not evidence of skill.
- **Debate.** The dissent log and the commutator δ are marked *not run* until the S4 debate exists.

```powershell
.\.venv\Scripts\python.exe -m scenariosense card DFSA-<id>
```

The command writes `artifacts/cards/<event>-<time>.md` and a `.json` with the full call record and provenance:
config and prompt hashes, model digest, RAG manifest and the source ids offered.

## S4 convergence maths and the interface contract

The 7-agent layer (`agents/`, `orchestration/`) belongs to Aishwarya (CLAUDE.md §13). This branch adds only:

- **`eval/convergence.py`** — the pre-registered maths the debate and the H6 evaluation share:
  - the commutator δ = d(a(P→Q), a(Q→P));
  - the evidence-share × δ quadrant;
  - the next step per round;
  - the H6b agreement-only comparator and the fragility label.

  Thresholds are read from `prereg/preregistration.yaml`. Two rules are marked `preregistered=False` until an
  amendment fixes them: combining δ across sensor pairs (proposed: max) and the action at the round cap.
- **`contracts/S4_interface.md`** — a *proposal* for agreement. It covers what S4 can import (retrieval, the
  evidence gate, the S3 card, LLM clients), the `DebateState` and `SensorOutput` shapes, the DL-1/2/3 output
  schema, and the open decisions to settle before any H6 run.

## S5 observability: the audit and trace log (`observability/audit.py`, `config/observability.yaml`)

Every layer appends to a **hash-chained JSONL log** in `artifacts/audit/<name>.jsonl`.

- **Record format.** Each record holds `seq, ts, layer, kind, actor, subject, run_id, payload, refs, prev, hash`.
  The `hash` is the SHA-256 of the record's canonical JSON; `prev` is the previous record's hash.
- **Links.** `refs` point to earlier records. For example, a scenario card refers to its retrieval, LLM-call and
  evidence-gate records, so `lineage` walks any card back to the exact sources, prompt hash, model digest and gate
  verdicts.
- **Guarantee: tamper-evident, not tamper-proof.**
  - An edited, deleted, inserted or reordered record fails `audit verify`, which names the first bad record.
  - Anchors catch truncation from the end. The head is written to a side file every 100 records, and on demand to
    MLflow.
  - A local file can always be rewritten wholesale; the off-file anchor exists for that case.
- **No secrets.** Credential-like keys (`api_key`, `Authorization`, …) are redacted. The *values* of the secret
  settings (API keys, the SEC contact name and email) are replaced wherever they appear, before anything is hashed
  or written.
- **Already wired in.** `card` writes four linked records per card. S4 agents append the same way (see
  `contracts/S4_interface.md`).

```powershell
.\.venv\Scripts\python.exe -m scenariosense audit verify
.\.venv\Scripts\python.exe -m scenariosense audit trace DFSA-<id>
.\.venv\Scripts\python.exe -m scenariosense audit lineage <hash-prefix>
.\.venv\Scripts\python.exe -m scenariosense audit anchor "before H5 run"
```

## S6 serving: API, committee cockpit, live-data scheduler (`serving/`, `config/serving.yaml`)

**API** — FastAPI, local only (`127.0.0.1:8765`). There is no authentication layer yet.

- It computes everything per request and serves **no stored numbers**.
  - `/events` serves source records through read-only DuckDB views, each row with its `source_url`. Synthetic rows
    are never served. Amounts are labelled as published penalties (a loss proxy).
  - `/retrieve` and `/gate` run retrieval and the evidence gate live.
  - `/cards` generates an evidence-gated card now and writes its audit trail. It handles one card at a time, because
    the CPU and memory are the limit.
- **The committee decides, not the system.** `/committee/decisions` records the human committee's decision against
  a card's audit record, in its own hash-chained log. Use a committee or role name, not personal names.
- **No autonomy.** Orbit 3 is refused at start-up.

**Cockpit** — Gradio at `127.0.0.1:7860`. It is a thin client of the API with four tabs: Events, Scenario card
(including what the evidence gate rejected), Committee decision, and Audit.

**Scheduler** — run it from cron or Task Scheduler.
- `schedule run` executes whichever jobs are due: GDELT daily, macro weekly, then the event rebuild.
- It records each outcome in the `scheduler` audit log.
- Dependent jobs are skipped when a prerequisite fails.
- Overlapping runs are refused.
- **The SEC collector is never scheduled**, because it sends your contact email to sec.gov.

```powershell
.\.venv\Scripts\python.exe -m scenariosense serve api
.\.venv\Scripts\python.exe -m scenariosense serve cockpit
.\.venv\Scripts\python.exe -m scenariosense schedule due
schtasks /Create /TN ScenarioSenseLive /SC HOURLY /TR "\"D:\path\to\prototype\.venv\Scripts\python.exe\" -m scenariosense schedule run"
```

On Linux or macOS the hourly cron line is
`0 * * * * cd /path/to/prototype && .venv/bin/python -m scenariosense schedule run`.
The `schtasks` command must run from the prototype folder, because the task starts there.

**Not built.** Docker, which the spec lists as optional.

## Open blockers (CLAUDE.md §11)

- **Resolved 13 Dec 2026 against the CBUAE Rulebook text:** data residency is Art. 8.9 only (Art. 17 is
  Enforcement & Sanctions); Art. 5 is Role of Senior Management; Art. 7 is Internal Control System. All 20 titles in
  `uae.yaml` are now read from the primary text. `ArticleIndex.require_mappable()` still refuses any article or
  topic marked unverified or blocked, for the other GCC profiles and for future edits.
- Non-UAE GCC profiles are **provisional** (regulator-landscape assessment). They are not data-verified, and the
  code derives Tier C/B for them, never A.
