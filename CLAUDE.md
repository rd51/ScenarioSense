# CLAUDE.md — ScenarioSense UAE

> Read this file fully before writing any code. It is the single source of truth for
> what this prototype is, how it is structured, and the rules you must not break.
> When this file and any other document disagree, **this file wins** — except on
> regulatory facts, where the primary CBUAE/GCC sources win.

---

## 1. What this is

**ScenarioSense UAE** — an LLM-augmented, scenario-based **operational-risk** decision-support
system for UAE licensed financial institutions, designed to generalise across the GCC.

Course project: *AI in Finance (MAIB AI 217)*, SP Jain School of Global Management
(Dr. Debashis Guha). Final deliverable is a **working software prototype** (35% weight).
The project also converts into a research paper, so the build must be honest and reproducible, not a demo.
While building the prototype do not treat this project as just a mere submission, but a first step towards solving a actual problem in UAE.
Any solutions, prposed ideas, planning should not be limited to this folder only. 

**The one-sentence thesis.** A transfer-based, evidence-grounded, multi-agent pipeline produces operational-risk scenario assessments for a data-poor jurisdiction (UAE) that are measurably
**more complete, better calibrated, more traceable, and better aligned to regulation** than an human-expert checklist, a single ungrounded LLM, and/or classical LDA — and a configurable sensor-fusion architecture with a **commutator-based convergence diagnostic** makes that pipeline stable and
adoptable across the GCC.

**Two outputs, kept separate:**
- **Research output** — the *method* + a *measured comparison* on four dimensions
  (completeness, calibration, traceability, regulatory fit). This is the paper's spine.
- **System output** — a **scenario card** per trigger event: impact range with uncertainty band,
  failure paths / control gaps, CBUAE article mapping, assumptions, evidence trail, and (from the
  agent layer) a dissent log + terminal commutator δ. **A human risk committee decides; the system never decides.**

---

## 2. Non-negotiable principles (these govern every build decision)

1. **Problem first, technology second.**
2. **Research contribution over demonstrations** — the method + measured comparison, not "agents talking".
3. **Evidence over AI-generated confidence** — no claim on a card without a retrievable source (the *evidence gate*).
4. **Disagreement over artificial consensus** — the Devil's Advocate is load-bearing; mixing providers suppresses conformity.
5. **Quantitative validation over invented numbers** — *every number on a card comes from a fitted model, never from the LLM.*
6. **Realistic data over unrealistic assumptions** — synthetic data is separate and labelled; penalties are a loss *proxy*.
7. **Regulatory alignment over name-dropping** — map to specific CBUAE articles, not "Basel" as a badge.
8. **Human accountability over autonomy** — Orbit 1–2 only; never autonomous.
9. **Measurable improvement over subjective claims** — defined metrics vs. real baselines.
10. **Reproducibility over one demonstration** — fixed seeds, versioned prompts, MLflow, a data card.

**REPORT THE NULLS.** If a model loses to its baseline, if a metric is uninformative, if UAE severity can't be fitted on 13 amounts — say so in the output and the logs. Honest failure is a valid result. Never fabricate numbers, article titles, or data to make something look finished.

---

## 3. Architecture — six layers, built bottom-up

Build in this order. Each layer depends on the one below; do not start a layer until the one below passes its check. See `docs/ScenarioSense_Architecture.png` and
`docs/ScenarioSense_Technical_Specification.pdf` for the full picture and formulas.

```
S6  Serving & interface     FastAPI + DuckDB (runs models live, serves no stored numbers),
                            cron live-data scheduler, Gradio committee cockpit, MLflow, Docker (optional)
S5  Observability           evidence gate + immutable audit/trace log — runs beside every layer
S4  Orchestration           7-agent sensor fusion, LangGraph StateGraph + append-only DebateState,
                            commutator convergence protocol
S3  Scenario generation     RAG over enforcement corpus + CBUAE text; evidence-gated scenario card
S2  Deep-learning models    DL-1 (XLM-R classifier), DL-2 (neural conditional GPD tail),
                            DL-3 (Transformer Hawkes)
S1  Data                    enforcement events + macro covariates + news; 3-layer transfer design
```

**Build order (do these in sequence):**
1. **Data layer first** — consolidate the raw enforcement CSVs into one normalised event table.
   `data/raw/` does not exist yet and the normaliser currently reads nothing — **this is the first task.**
2. **Baselines before deep models** — fit and *lock* all baselines (TF-IDF+SVM, unconditional GPD/LDA,
   Poisson, expert checklist, single LLM) *before* building DL-1/2/3. Baselines define what "better" means.
3. **DL-1 / DL-2 / DL-3** — each tested against its own baseline the moment it is built.
4. **LLM scenario layer + evidence gate.**
5. **Orchestration** — the 7-agent debate, commutator, convergence protocol.
6. **Serving + observability** — API, live inference, traceability layer, Gradio cockpit.

---

## 4. The deep-learning models (S2)

| Model | What it does | Formula | Baselines it must beat | Hypothesis |
|---|---|---|---|---|
| **DL-1** Event classifier | Basel L1 event-type classification on XLM-R; handles Chinese (P-COLD) + English (US/EU) train, English UAE test | `L_CE = −Σ_c w_c y_c log p_c`, `p = softmax(W·XLM-R(x)+b)` | TF-IDF+SVM, naive Bayes, LLM zero/few-shot | H1 (macro-F1) |
| **DL-2** Neural conditional tail | Heavy-tail severity; GPD params are NN functions of covariates | `G(y;ξ,σ)=1−(1+ξy/σ)^(−1/ξ)`, `(ξ(x),σ(x))=NN_θ(x)` | unconditional GPD, covariate-GAM GPD, boosted-tree GPD | H2 (tail quantile loss, VaR) |
| **DL-3** Transformer Hawkes | Temporal clustering of events; intensity conditioned on macro covariates | `λ(t)=μ(z(t))+Σ_{t_i<t} φ(t−t_i;H_t)` | homogeneous + non-homogeneous Poisson | H3 (held-out log-lik; branching<1) |

Stack: PyTorch; Hugging Face (XLM-R); numbers come from these models, never the LLM.

---

## 5. The 7-agent orchestration (S4)

Six partial-view **sensors** + one fusion **Arbiter**. Each reads/writes an append-only
`DebateState`. Implement as a LangGraph `StateGraph` with conditional edges.

| # | Agent | Role | Reads | Writes |
|---|---|---|---|---|
| 1 | Risk Analyst | quant core; Kind-1 band | trigger, DL-1/2/3 outputs, RAG precedents | event class, severity/frequency, precedents |
| 2 | Regulatory | CBUAE article mapping; DFSA/VARA precedents | trigger, scenario draft, CBUAE text | article mapping, gap flags |
| 3 | Macro-Geo | macro context; conditions DL-3 + Kind-2 | trigger, FRED/EIA/GPR/IMF covariates | covariate readings, regime indicators |
| 4 | News & Early Warning | discovers unseen events + anomaly spikes | trigger, GDELT DOC + Events/GKG | candidate signals *with confidence* (never confirmed amounts) |
| 5 | **Verifier (maker-checker)** | checks numbers + sourcing; **escalates on failure, NEVER overrides** | all prior sensor outputs, fitted models | verification flags, rejected claims |
| 6 | Devil's Advocate | permanent contrarian; runs on a **different LLM provider** | all prior sensor outputs | ≥1 unstated assumption, missing failure path, thin-evidence challenge/round |
| 7 | Arbiter (fusion) | non-participant synthesiser; final card + terminal δ | all sensor outputs, cross-exam log, δ estimates | scenario card; minority report if unresolved |

**DebateState (append-only):** `sensor_outputs`, `cross_exam_log`, `commutator_estimates`,
`evidence_share`, `convergence_status`, `scenario_card`.

**Debate flow:** independent openings (parallel) → attributed cross-examination (DA must fire;
commutator estimated by running the round **both orders**, `δ = d(a(P→Q), a(Q→P))`) →
convergence check (evidence-share × δ quadrant: consolidate / continue / expand / withhold;
round cap = 5) → Verifier maker-checker gate → Arbiter synthesis → human committee.

**Distance `d`** = composite of event-type disagreement (categorical) + severity/frequency
normalised gap (numerical) + Jaccard distance on CBUAE article sets + ordinal risk-rating distance.

**Two config dials:** (1) sensor menu — 3 / 5 / 7 / custom; (2) autonomy orbit — 1 in-loop /
2 on-loop (held here) / 3 autonomous (**never used**). Per-institution params: active sensors,
δ_max, evidence-share minimum, round cap, LLM-provider-per-agent.

---

## 6. Forward prediction — three kinds, never blurred

- **Kind 1 (headline):** given a trigger that HAS appeared, how bad could it plausibly get →
  severity/frequency band from DL-2/DL-3 on the card.
- **Kind 2 (exploratory, auxiliary):** P(an op-risk event starts within horizon h | leading indicators) —
  a horizon-based probabilistic classifier, backtested (ROC/AUC, asymmetric cost: missed ≫ false alarm).
- **Kind 3 (demo):** a genuinely new post-cutoff event via the cron feed → assessed live → provably
  not memorised. Shows the *process*; accuracy is proven on Kind-2 history, NOT by the live call "coming true".

Monte-Carlo scenario generation over fitted tails is **parked future work** — do not build it in v1.
v1 produces a single band directly.

---

## 7. Data layer (S1) + the 3-layer transfer

**Sources** (all free unless noted; keys go in `.env` — see `secrets/`):
- US/EU enforcement: OCC, SEC EDGAR (declare contact email), Fed, FinCEN, CFPB, FDIC — training domain.
- P-COLD (China, 1,299 labelled) — cross-lingual training backbone (`data/external/pcold/`).
- UAE regulators: CBUAE (61), DFSA (147), VARA (46) = 254 — retrieval precedents + out-of-domain test.
- Macro covariates: FRED (key), EIA (key), GPR index, IMF.
- News: GDELT DOC 2.0 + Events/GKG (no key).
- **X/social: dropped (paid) — do not use.**

**3-layer transfer (do not violate):**
- **L1 Retrieval:** UAE actions ground each card (traceability).
- **L2 Light adaptation:** covariate-shift reweighting to UAE exposure mix; weights smoothed + capped;
  at most ONE severity-scale parameter; assumption stated + tested (H4).
- **L3 Test-only:** UAE events never train a severity tail. No UAE-specific loss-distribution claim.

**Honest constraints to encode, not hide:** penalties ≠ losses (conduct/AML proxy); only 13 UAE
amounts (UAE severity exploratory); VARA 44/46 licensing breaches; row counts for OCC/SEC/Fed TBC.

---

## 8. GCC Integration Layer

Every GCC state is one **jurisdiction profile** (9 fields): A·Exposure (institution_type_mix,
asset_concentration) → feeds S1 reweighting; B·Regulatory (article_index, critical_operations,
reporting_tiers, data_residency) → feeds S3 RAG + S4 Regulatory agent; C·Evidence (precedent_corpus,
monetary_amounts, can_validate) → decides validation. A jurisdiction swap injects **only at S1/S3/S4**;
S2/S5/S6 are untouched (**a swap retrains nothing**). Implement the profile as a config object
(e.g. `jurisdiction_profile.yaml` / a Pydantic model), with the UAE profile as the reference instance.

**`can_validate` rule:** `True` iff the jurisdiction has **≥ 30 held-out post-cutoff events with
known outcomes** (same threshold as H5). **Tier A** (Reference) = can validate; **Tier B** (Deploy-only) =
runs but makes no accuracy claim; **Tier C** (Declared) = profiled, not deployable. Only UAE is Tier A;
non-UAE ratings are **provisional** (regulator-landscape assessment, not data-verified). See
`docs/ScenarioSense_GCC_Layer.png`.

---

## 9. Hypotheses (pre-register metrics + thresholds BEFORE any test run)

H1 DL-1 beats classical+LLM baselines (macro-F1). H2 neural tails beat unconditional/EVT (tail quantile
loss, VaR). H3 Hawkes beats Poisson (held-out log-lik; branching<1). H4 reweighted transfer beats
UAE-only/un-weighted (divergence of predicted vs realised mix). H5 cards more complete/traceable/
regulation-aligned, calibration no worse (paired bootstrap, Holm-corrected, ≥30 held-out post-cutoff
events). H6a 7-agent > single-LLM (recall, stability). H6b commutator detects fragile consensus
(ROC-AUC > agreement-only). H6c 3-agent > single-LLM, with degradation vs 7-agent.

**Test discipline:** rolling-origin temporal splits + group-by-institution (no look-ahead, no entity
leakage); LLM tested only on post-cutoff events; metrics/thresholds locked before any run; bootstrap
CIs, paired tests, Holm correction, Kupiec-type VaR backtest.

**Three gates:** Prove (each component beats own baseline) → Scale (pipeline beats checklist+single-LLM
on 4 dims) → Orchestrate (H6a/b/c).

**Four ways this fails (design against all four):** automating today's workshop instead of redesigning;
skipping the data/knowledge foundation; no measured trust path; treating it as tooling not a method.

---

## 10. Tech stack

Python, pandas, Playwright, pdfplumber, Parquet (ETL) · PyTorch + Hugging Face (DL) ·
FAISS or Chroma + a local sentence-transformer/MiniLM (RAG) · LangGraph StateGraph (orchestration) ·
**local open-weight LLMs for the sensors; a different model for the Devil's Advocate** (free provider
heterogeneity; keeps the commutator double-run cheap) · FastAPI + DuckDB (serving) · cron (live data) ·
MLflow + fixed seeds + versioned prompts (tracking) · Gradio (cockpit) · Docker (final, optional).

**Cost posture:** only free key-signups are required (FRED, EIA, SEC contact email). The only possible
spend is optional paid-LLM calls for demo polish — and even that can be zero with two open-weight models.

---

## 11. Open blockers (verify before the dependent step; do NOT guess)

- **RESOLVED 13 Dec 2026 — CBUAE C 1/2026 article index**, read from the primary text on the CBUAE Rulebook
  (rulebook.centralbank.ae, operational-risk-management-regulation): Art.5 = Role of Senior Management;
  Art.7 = Internal Control System (7.13 stress tests, 7.14 independent penetration testing); Art.8.9 = Master
  System of Record stored in the UAE (the only data-residency clause; defined in 1.17); Art.17 = Enforcement &
  Sanctions (not data residency); Art.10 = Risk Data & Systems; Art.14 = Shari'ah Non-Compliance Risk;
  Art.3.4–3.5 = critical operations; reporting tiers = 4h (15.2.1), 24h (15.2.2), 72h for high-risk Incidents
  (15.3). Full index in `config/jurisdictions/uae.yaml`. Still secondary-only: issue date 3 Feb 2026 and Notice
  CBUAE/BIS-RD/2026/4047.
- Non-UAE GCC tier ratings are provisional — do not present them as data-verified.

---

## 12. Repo layout (target)

```
prototype/
  CLAUDE.md                 ← this file
  ONESHOT_PROMPT.md         ← the build prompt to paste into Claude Code
  .env.example              ← copy to .env and fill (never commit .env)
  secrets/                  ← .env lives here; git-ignored
    README.md
  docs/                     ← design docs (read-only reference)
    ScenarioSense_Architecture.png
    ScenarioSense_GCC_Layer.png
    ScenarioSense_Technical_Specification.pdf
    ScenarioSense_References_APA.pdf
    AIF_Proposal_Group 5.pdf
  src/                      ← you create this
    data/  models/  rag/  agents/  orchestration/  serving/  eval/
  data/
    raw/  processed/  external/pcold/  synthetic/
  tests/
  mlruns/
```

**Golden rules while building:** never commit `.env` or anything in `secrets/`; never put synthetic
rows in `data/raw`; every stored row carries its source URL; every scenario-card number is traceable to
a fitted model; pre-register before you test; and when something doesn't work, report it — don't fake it.

---

## 13. Team ownership (who builds what)

Four people now work on separate branches in parallel, each from their own machine. **Check this table
before touching a package that is not yours.** Standing assignments as of 14 Dec 2026:

| Person | Owns | State as of 14 Dec 2026 |
|---|---|---|
| **Rakshanda** | `src/scenariosense/data/`, `baselines/`, `eval/`, `models/` (DL-1/2/3) | data/baselines/eval built; `models/` (DL-1/2/3) is the open build — the next big piece |
| **Aishwarya** | `src/scenariosense/agents/`, `orchestration/` | both still placeholders — building the 7-agent layer from scratch |
| **Sarth** | `src/scenariosense/gcc/`, `config/jurisdictions/*.yaml` (all but `uae.yaml`, already built) | `profile.py` / `readiness.py` started; 5 of 6 jurisdiction profiles still provisional |
| **Krish** | non-technical — the CBUAE-framework rationale (why C 1/2026, why generalise to the GCC, why only UAE is validated) | writes directly into the report/deck, not into this repo |

**Not yet assigned:** `src/scenariosense/rag/`, `observability/`, `serving/` — still placeholders, no
owner yet; decide as a team whether these stay out of scope for this submission.

**Rule:** don't edit another person's package without checking with them first. Interface contracts
(DL-1/2/3's output schema; the jurisdiction-profile schema) must be agreed on *before* building against
them, not discovered at integration time. Each person's full guide is in `docs/Team_Guide_*.pdf`.
