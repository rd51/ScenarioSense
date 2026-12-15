# S4 interface contract — PROPOSAL, pending Aishwarya's agreement

Status: **draft for agreement**, written 14 Dec 2026 on the `data / models / eval` side (Rakshanda).
Owner of the S4 build: **Aishwarya** (`agents/`, `orchestration/`, CLAUDE.md §13).

CLAUDE.md §13 says interface contracts are agreed *before* anyone builds against them. Nothing in `agents/` or
`orchestration/` was written for this proposal. Everything below can be changed. Once you both agree, record it
here with the date and bump the version.

---

## 1. What S4 can import today

### 1.1 Shared maths — `scenariosense.eval.convergence` (built and tested: `tests/test_convergence.py`)

There is one definition of d, δ and the quadrants. Both the debate and the H6 evaluation use it, so they cannot
drift apart.

| Function | What it does | Pre-registered? |
|---|---|---|
| `Protocol.from_prereg(**dials)` | Reads `round_cap` 5, `delta_max` 0.15, `evidence_share_min` 0.6 and the d weights from `prereg/preregistration.yaml`. Per-institution dials are overrides; `protocol.is_preregistered` says whether a run used the pre-registered values. | yes |
| `commutator_delta(forward, reverse)` | δ = d(a(P→Q), a(Q→P)) on two `CardView`s | yes |
| `quadrant(delta, evidence_share)` | consolidate / continue / expand / withhold. Both boundaries are inclusive. A missing evidence share counts as below the minimum. | yes |
| `next_step(delta, evidence_share, round_no)` | Returns `Step(quadrant, action, reason, preregistered)`. Actions: `synthesise`, `next_round`, `expand_evidence`, `withhold`, `synthesise_with_minority_report`. | the at-cap rule is **not** (see §4) |
| `aggregate_delta(deltas, how="max")` | One δ for a round with several ordered pairs | **not** (see §4) |
| `agreement_only(views)` | The H6b comparator: the share of sensors agreeing on the modal (event type, risk rating) pair | yes |
| `fragile(final_fwd, final_rev)` | The H6b secondary label: d > 0.25 | yes |

`CardView(event_type, band_mid, articles, risk_rating)` lives in `scenariosense.eval.metrics`. The weighted sum
`composite_distance` is there too.

### 1.2 Retrieval and the evidence gate — `scenariosense.rag` (built and tested; no owner yet in §13)

- `RagIndex.load()`, then `search(query, k, as_of, exclude_event_id, collections, regulators) -> list[Hit]`.
  - The pre-registered time guard is applied **before** scoring.
  - Each `Hit` carries: `chunk_id`, `score`, `dense_rank`, `lexical_rank`, and the chunk row. The row holds
    `event_id`, `regulator`, `action_date`, `source_url`, `text`, `article_id` and `amount_usd`.
- `EvidenceGate(index, as_of, exclude_event_id, model_outputs, article_index)`.
  - `.check(Claim(text, citations, quote, model_ref, articles, quotes))` returns a `GateResult` with `passed` and
    `reasons`.
  - `.run(claims)` returns `{claims, n_claims, n_passed, evidence_share}`.
  - `model_outputs` maps a model-output reference such as `"DL-2:<run>:q90"` to its numbers. This is how a number
    on a card is traced to a fitted model.
- `ScenarioCardGenerator(client, index, dl1_predict=...)`, then `.assess(event_id, trigger, as_of, source_url)`.
  - It returns `(ScenarioCard, LLMCall)`. This is the single-pass S3 card, which is also the H6a/H6c comparator.
  - Its `ScenarioCard` fields are: `event_type`, `event_type_source`, `failure_paths`, `control_gaps`,
    `articles`, `assumptions`, `unsupported`, `precedents`, `severity_band_usd`, `risk_rating`,
    `evidence_share`, `dissent_log`, `commutator_delta`, `debate_status`, `provenance` and `.view()`, which
    returns a `CardView`.
  - Every item is `{section, code, statement, quotes: {source_id: quote}, passed, reasons}`.

### 1.3 LLMs — `scenariosense.llm`

- Use `OllamaClient.for_role("LOCAL_LLM_MODEL")` for the sensors, the Verifier and the Arbiter, and
  `for_role("DEVILS_ADVOCATE_MODEL")` for the Devil's Advocate. `config.py` already refuses the same model for
  both roles.
- Constructing a client runs the training-cutoff registry gate. Entry points also call
  `llm_registry.require_llm_cutoffs()`.
- `ScriptedLLM(answer_fn)` is the test double. No network is needed to test a graph.
- Every call returns an `LLMCall` carrying the messages hash, the model digest and the options. Write these to the
  trace log; `write_calls_jsonl` already exists.

### 1.4 Audit trail — `scenariosense.observability.audit` (built and tested: `tests/test_audit.py`)

- `AuditLog("debate").append(kind, payload, layer="S4", actor="<agent>", subject=event_id, refs=[...])` returns
  the record with its `hash`.
- Proposal: every `DebateState` append also writes one audit record, with `refs` pointing at the records it builds
  on. Then `audit lineage <card hash>` reconstructs the whole debate behind a card.
- Secrets are redacted on write; `audit verify` checks the chain.

---

## 2. Proposed: what each sensor writes into `DebateState`

The `DebateState` keys come from CLAUDE.md §5. Every list is **append-only**: an entry is never edited or removed,
and a correction is a new entry that points at the old one.

```text
DebateState
  trigger            {event_id, text, as_of, source_url}                       # set once
  sensor_outputs     [SensorOutput]                                            # append-only
  cross_exam_log     [{round, order: "P>Q"|"Q>P", from, to, challenge, response, citations}]
  commutator_estimates [{round, pair: [P, Q], delta, forward: CardView, reverse: CardView}]
  evidence_share     [{round, value, n_claims, n_passed}]                      # from EvidenceGate.run
  convergence_status [{round, quadrant, action, reason, preregistered, protocol}]   # from next_step
  scenario_card      ScenarioCard | None                                       # written by the Arbiter only
```

```text
SensorOutput
  agent        "risk_analyst" | "regulatory" | "macro_geo" | "news" | "verifier" | "devils_advocate"
  round        int
  model        model id + digest (from LLMCall)
  view         CardView | None          # the sensor's own reading, used by d and by agreement_only
  claims       [Claim]                  # each one goes through the EvidenceGate; failures stay, with reasons
  numbers      [{value, model_ref}]     # Risk Analyst only; model_ref must be a key of model_outputs
  flags        [str]                    # Verifier: escalations (never overrides); DA: >= 1 challenge per round
  call_ref     messages_sha256 of the LLMCall
```

Rules carried over from CLAUDE.md:

- **Numbers.** Every number comes from a fitted model. The Risk Analyst reads DL-1, DL-2 and DL-3 outputs and
  writes `model_ref`s, never free numbers.
- **Verifier.** It escalates and never overrides. A failed check adds a flag and a rejected claim; it never
  rewrites another sensor's output.
- **Devil's Advocate.** It runs on the other model and fires every round, with at least one challenge: an unstated
  assumption, a missing failure path, or a thin-evidence challenge.
- **Arbiter.** It does not take part in the debate. Its card adds `dissent_log`, the terminal `commutator_delta`,
  `convergence_status` and, when the debate ends unresolved, a `minority_report`.
- **Autonomy.** The system runs at Orbit 2 (on-loop). The graph ends at the human committee, never at an action.

---

## 3. Proposed: model outputs S4 reads from `models/` (Rakshanda)

| Model | Output (proposed) | Status |
|---|---|---|
| DL-1 | `{model_ref: "DL-1:<run>", event_type, probabilities: {code: p}}` | built; the full training run is pending |
| DL-2 | `{model_ref: "DL-2:<run>:q05" / ":q95", band_low_usd, band_high_usd, level: 0.90, covariates, note: "penalty proxy, not loss"}` | built (`models/dl2.py`); not run on real folds |
| DL-3 | `{model_ref: "DL-3:<run>", rate_per_year, interval, branching_ratio, horizon}` | built (`models/dl3.py`); not run on real folds |
| Kind-2 | `{model_ref: "Kind-2:<cfg>", stream, as_of, horizon_days: 90, target, p, threshold, alarm, note}` - from `models.kind2.score_now`; **auxiliary**: for the Macro-Geo / News agents, never a number in the card's band | built (`models/kind2.py`); not backtested on real data |

Until DL-2 and DL-3 exist, cards carry **no band, frequency or rating**. They say so rather than filling the gap.
In `CardView` terms, `band_mid` and `risk_rating` are `None` on every card. d then compares only event type and
articles: the other two terms are 0, because they are missing on both cards. **δ is therefore a lower bound
until DL-2 and DL-3 land. Report it that way.**

---

## 4. Open decisions — need team agreement and a prereg amendment before any H6 run

1. **Combining δ across pairs.** How is one round's δ formed from several ordered pairs?
   - Proposed: `max`, so the most order-dependent pair decides.
   - Alternatives: `mean`, or one fixed pair such as Risk Analyst vs Devil's Advocate. This choice changes H6b.
2. **Which pairs run in both orders.** Running all pairs doubles the cost of every round.
   - Proposed: every (sensor, Devil's Advocate) pair, plus (Risk Analyst, Regulatory).
3. **What δ compares.** Proposed: the Arbiter's draft `CardView` after each ordering, so the Arbiter runs twice
   per round.
4. **At the round cap.**
   - Proposed: an unresolved continue or expand goes to Arbiter synthesis with a minority report.
   - withhold means no card at any round.
   - This is coded in `next_step` with `preregistered=False`.
5. **The H6b injection protocol.** The 30 injected cases each give one sensor a contradicting but plausible
   precedent. They must be written and hashed before any run.
6. **Sensor menus for H6c.** The 3-agent menu is Risk Analyst + Regulatory + Arbiter (pre-registered). The 5-agent
   menu is not yet defined.
7. **Ownership of `rag/` and `observability/`.** These are unassigned in §13. `rag/` is built; the team decides
   whether it stays in scope and who maintains it.
