# ScenarioSense UAE - hypotheses H1-H6c, metrics, thresholds, splits, comparators

> Generated from `prereg/preregistration.yaml` (the authoritative file). Do not edit by hand.

**Locked** v1.6 at 2026-12-14T20:36:28+00:00 - SHA-256 `35f8360846da8282eaaa9f6b409248df387aea2eb2d74b46dbc1e29055909238`

## Protocol

- **version**: 1.6
- **title**: ScenarioSense UAE - hypotheses H1-H6c, metrics, thresholds, splits, comparators
- **drafted**: 2026-12-09
- **authority**: CLAUDE.md §9 + Technical Specification §6-7; this file wins on operational detail
- **data_cut**: events with action_date <= 2026-11-26 (Data Sprint 1 scrape date); later events are live-demo (Kind 3) only

## Global

- **alpha**: 0.05
- **ci_level**: 0.95
- **bootstrap**:
  - **resamples**: 10000
  - **method**: percentile
  - **paired**: True
  - **seed**: 42
- **multiplicity**: Holm within H5's three primary metrics; each other hypothesis is its own family (no cross-H correction)
- **seeds**:
  - **global**: 42
  - **model_reruns**:
    - 42
    - 43
    - 44
    - 45
    - 46
- **report_nulls**: every hypothesis is reported, including failures, nulls and 'not testable' outcomes
- **llm_training_cutoff**:
  - **value**: 2024-08-31
  - **models**:
    -
      - **role**: sensors, Verifier, Arbiter, single-LLM baselines
      - **id**: llama3.1:8b
      - **vendor**: Meta
      - **cutoff**: 2023-12
      - **source**: https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md
    -
      - **role**: Devil's Advocate
      - **id**: gemma3:4b
      - **vendor**: Google
      - **cutoff**: 2024-08
      - **source**: https://gemma.ai/models/gemma-3/
  - **model_change_rule**: changing any model to one with a later cutoff needs an amendment that moves this value; the startup gate refuses a configured model whose cutoff is after it
  - **held_out_at_value**: 82 UAE enforcement actions after 2024-08-31 (CBUAE 28, DFSA 12, VARA 42) in events.parquet sha256 0331302e...; 42 of 82 are VARA, mostly licensing breaches (flagged for team review)
  - **rule**: Set (by amendment, before any LLM-involving run) to the LATEST training cutoff of any LLM used. LLM-involving tests use only events with action_date strictly after it. The harness refuses while null.
  - **consequence_measured**: UAE keeps >= 30 held-out post-cutoff events only if cutoff <= 2025-07-23 (data card)
  - **max**: 2025-07-23
  - **applies_to**: EVERY LLM that sees held-out events: sensors, Verifier, Arbiter, Devil's Advocate, single-LLM baselines
  - **documentation_rule**: cutoff read from the vendor's model card/docs (config/llm_models.yaml); undocumented = not allowed; month precision = last day of the month
- **splits**:
  - **temporal**: rolling-origin, annual origins; train on events dated < origin, test on [origin, origin + 1y)
  - **group_by_institution**: events of any institution present in a test fold are removed from that fold's training data
  - **anonymised_entities**: anonymised UAE parties cannot be grouped; leakage for them is unverifiable and reported
  - **date_precision**: month-precision events count as post-origin/post-cutoff only if the whole month is after it
  - **batch_dates**: same-day batch publications (e.g. VARA 10 actions on 2025-01-02) are flagged; see H3 for handling
- **leakage_guards**:
  - **rag**: when evaluating event e, the retrieval corpus contains only events dated before e, excluding e itself
  - **transfer_L3**: UAE events never train or fit a severity tail; they are retrieval precedents (L1) and test-only (L3)
  - **weak_labels**: weak_keyword_v1 labels are never used as TEST labels for any hypothesis
- **gold_labels**:
  - **uae**: All UAE enforcement actions (data/annotation/uae_gold_queue.csv) are labelled by 2 annotators independently (Basel L1, failure paths, CBUAE C 1/2026 articles), from the regulator's own document; Cohen's kappa reported per field; disagreements adjudicated by a third member; adjudicated label = gold.
  - **instruments**: v1.5: failure paths are coded with config/annotation/failure_paths_v1.yaml (FP01-FP20, FP99), so gold and card failure paths are comparable sets (H5 completeness); procedure in data/annotation/GUIDELINES.md. For set fields kappa is the mean of per-code binary kappas, with mean Jaccard alongside.
  - **us_dev**: a stratified 300-event US subset gets the same protocol for development/validation only; v1.5: 60 events per regulator (OCC, FRB, SEC, CFPB, FinCEN), simple random within regulator, seed 42 (data/annotation/us_dev_queue.csv)
  - **known_outcome**: an enforcement action whose published regulatory outcome (action type) is known

## Hypotheses

### H1 - DL-1 (XLM-R, class-weighted CE) beats classical and LLM baselines at Basel L1 event-type classification

- **model**: XLM-R base; L = -sum_c w_c y_c log p_c with w_c = N/(K*N_c), capped at 10
- **comparators**:
  - TF-IDF (word 1-2 + char 2-5) + linear SVM, class_weight=balanced, C tuned on validation
  - Complement naive Bayes on the same features
  - LLM zero-shot (local sensor model, fixed versioned prompt)
  - LLM few-shot (k=5 per class drawn from training data, fixed seed)
- **fairness**: Lexical baselines cannot transfer Chinese->English, so they are trained on the SAME examples as DL-1 with P-COLD machine-translated zh->en by a pinned MT model (named by amendment before the run). This 'translate-train' setup prevents a straw-man comparison.
- **mt_model**: v1.5: Helsinki-NLP/opus-mt-zh-en, Hugging Face revision cf109095479db38d6df799875e34039d4938aaa6 (CC-BY-4.0), run locally on CPU; title and text translated separately, split into sentences at Chinese end punctuation, beam search 4, max 512 tokens per segment; output cached with model id + revision + source hash. Translations are training inputs only (never test labels); a 20-item bilingual spot check is reported.
- **training_data**: P-COLD gold (1,299) + US gold dev subset; P-COLD split 85/15 (seeded) for model selection
- **test_set**: UAE gold-labelled enforcement actions (English), out of domain
- **primary_metric**: macro-F1 over Basel L1 classes present in the gold test set
- **secondary**:
  - per-class F1
  - accuracy (reported, not decisive)
  - calibration (ECE)
- **decision_rule**: lower bound of one-sided 95% paired-bootstrap CI of (macroF1_DL1 - max baseline macroF1) > delta
- **delta**: 0.03
- **informativeness_rule**: If the UAE gold test set has fewer than 3 classes with >= 5 events each, UAE macro-F1 is declared UNINFORMATIVE: H1 is then decided on the US gold dev subset (held-out years) and UAE results are reported descriptively. Known risk: P-COLD is 82% IF/EF and 1.6% CPBP while UAE actions are mostly CPBP.

### H2 - Covariate-conditional neural GPD tails beat unconditional and covariate-EVT tails out of sample

- **data**: US monetary penalties (OCC CMP, FRB CMP, FinCEN and SEC amounts once parsed), USD, CPI-adjusted to Dec-2025 USD (FRED CPIAUCSL)
- **threshold_u**: 90th percentile of each training fold's amounts; sensitivity at 85th and 95th
- **min_exceedances**: 50
- **covariates**:
  - regulator
  - entity_sector
  - action_type
  - Basel L1 (DL-1 predicted)
  - macro state at action date (FRED)
- **comparators**:
  - unconditional GPD (classical LDA)
  - GAM-GPD (xi constant, log sigma smooth in covariates)
  - gradient-boosted GPD (Velthoen et al. 2023)
- **primary_metric**: quantile (pinball) loss at tau = 0.99 on held-out rolling-origin folds
- **secondary**:
  - pinball loss at tau = 0.95
  - VaR(99%) exceedance count
- **decision_rule**: lower bound of 95% bootstrap CI of the relative improvement vs the best comparator > 0 AND Kupiec POF test at 99% not rejected (alpha = 0.05) on pooled held-out folds
- **uae**: v1.6: the UAE amounts (176 after ADGM FSRA was added on 14 Dec 2026: CBUAE title 13, CBUAE document 14, DFSA document 68, FSRA document 81, of which 49 are CRS/FATCA tax-reporting penalties reported as a separate stratum; was 95 in v1.5, 13 before) are reported descriptively only (PIT values under the fitted US model); aggregate, per-entity, suspended and appeal amounts are flagged in the event table; no UAE loss-distribution claim (L3)

### H3 - Enforcement events self-excite (Transformer Hawkes beats Poisson)

- **prerequisite**: overdispersion test first (dispersion index of monthly counts, Cameron-Trivedi test); reported whatever the result
- **data**: event timestamps per US regulator; macro covariates z(t) from FRED/EIA/GPR
- **ties**: PRIMARY: same-day events by one regulator collapse into one batch event with mark = count. SENSITIVITY: uniform jitter within the day (seed 42)
- **comparators**:
  - homogeneous Poisson
  - non-homogeneous Poisson (log-linear in monthly z(t))
- **secondary_comparator**: exponential-kernel parametric Hawkes (shows whether the Transformer is needed; non-binding)
- **primary_metric**: held-out log-likelihood per event, rolling annual origins
- **decision_rule**: delta log-lik (THP - best Poisson) > 0 in >= 80% of origins AND pooled bootstrap 95% CI lower bound > 0 AND branching ratio < 1 with 95% CI upper bound < 1

### H4 - US/EU structure re-weighted to the UAE exposure mix predicts the UAE event-type mix better than UAE-only or un-weighted

- **target**: Basel L1 mix of UAE gold-labelled events after each origin
- **comparators**:
  - UAE-only (empirical mix of earlier UAE events, Laplace alpha = 1)
  - US un-weighted mix
- **reweighting**: importance weights w(sector) = p_UAE(sector) / p_US(sector), Laplace alpha = 1, capped at 10; effective sample size reported; at most ONE severity-scale parameter adjusted (DL-2 transfer only)
- **stability_assumption**: P(event type | sector) is shared by the US and UAE; tested by within-sector JSD, reported
- **primary_metric**: Jensen-Shannon divergence (base 2) between predicted and realised mix
- **decision_rule**: JSD(reweighted) < JSD of each comparator, with the 95% bootstrap CI of each difference entirely below 0

### H5 - ScenarioSense cards are more complete, traceable and regulation-aligned than the comparators, with calibration no worse

- **precondition**: >= 30 held-out post-cutoff UAE events with known outcomes; if not met, H5 is reported NOT TESTABLE
- **comparators**:
  - expert checklist: a fixed instrument written by the team BEFORE seeing post-cutoff events (Basel L1/L2 + C 1/2026 articles), versioned and hashed
  - single LLM (sensor model, no retrieval)
  - LLM + raw retrieval, no evidence gate
- **primary_metrics**:
  - **completeness**: failure-path recall vs gold failure paths
  - **traceability**: share of card claims with a retrievable source that supports the claim (annotator-verified)
  - **regulatory_fit**: recall of the gold C 1/2026 article set
- **calibration**: empirical coverage of the 90% severity band on events with known amounts; non-inferiority margin 10 percentage points vs best comparator; reported NOT ASSESSABLE if fewer than 10 such events
- **decision_rule**: paired bootstrap per metric, one-sided, Holm-corrected across the three primary metrics at alpha = 0.05; calibration non-inferiority must hold
- **article_index**: v1.4: the C 1/2026 article index was verified against the CBUAE Rulebook text on 13 Dec 2026 (config/jurisdictions/uae.yaml). Data residency is Art. 8.9 only (Art. 17 is Enforcement & Sanctions), so data-residency failures are scored in regulatory_fit like any other article; no events are excluded on this ground
- **anachronism_note**: most test events pre-date C 1/2026 (in force 14 Sep 2026); gold articles mean 'current article that governs this failure'

### H6a - 7-agent fusion is more complete and more stable than a single-LLM pipeline

- **comparators**:
  - single LLM
  - LLM without evidence gate
- **primary_metrics**:
  - **completeness**: failure-path recall (as H5)
  - **stability**: 1 - mean pairwise composite distance d across 5 reruns (seeds 42-46)
- **decision_rule**: both delta-recall and delta-stability have 95% bootstrap CI lower bound > 0

### H6b - The commutator delta detects order-dependent (fragile) consensus that agreement-only scores miss

- **design**: 60 cases: 30 controls + 30 injected-instability cases (pre-written injection protocol: one sensor receives a contradicting but plausible precedent), fixed before running
- **labels**:
  - **primary**: injected vs control
  - **secondary**: empirical fragility = final card changes by d > 0.25 when the whole debate is re-run in reversed agent order
- **comparator**: agreement-only convergence score (share of sensors agreeing on event type and risk rating)
- **primary_metric**: ROC-AUC
- **decision_rule**: 95% bootstrap CI lower bound of AUC(terminal delta) - AUC(agreement-only) > 0

### H6c - The 3-agent configuration (Risk Analyst + Regulatory + Arbiter) still beats a single LLM, with measurable degradation vs 7 agents

- **decision_rule**: on H6a metrics: 3-agent > single LLM AND 7-agent > 3-agent, each with 95% CI lower bound > 0

## Composite Distance D

- **weights**:
  - **event_type**: 0.25
  - **severity_frequency**: 0.25
  - **articles**: 0.25
  - **risk_rating**: 0.25
- **event_type**: 0 if equal Basel L1 code else 1
- **severity_frequency**: min(1, |log10 a - log10 b|) on the band mid-points (1 = an order of magnitude apart)
- **articles**: Jaccard distance on mapped C 1/2026 article sets; blocked/unverified articles excluded until resolved
- **risk_rating**: |r_a - r_b| / 4 on a 5-point ordinal scale

## Convergence Protocol

- **round_cap**: 5
- **delta_max**: 0.15
- **evidence_share_min**: 0.6
- **quadrants**:
  - **consolidate**: delta <= max and evidence >= min
  - **continue**: delta > max and evidence >= min
  - **expand**: delta <= max and evidence < min (possible conformity)
  - **withhold**: delta > max and evidence < min

## Kind2 Early Warning

- **status**: auxiliary - not a hypothesis
- **horizon_days**: 90
- **metric**: ROC-AUC on backtested rolling windows
- **cost_ratio_missed_to_false_alarm**: 10
- **threshold**: minimises expected cost on validation; recall at that threshold reported
- **baseline**: logistic regression on lagged event counts

## Gates

- **prove**: each component beats its own baseline: lower bound of improvement CI > 0 (H1-H4)
- **scale**: pipeline beats checklist + single LLM on the four dimensions (H5), >= 30 held-out post-cutoff events
- **orchestrate**: H6a / H6b / H6c decision rules met
