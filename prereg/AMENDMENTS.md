
## v1.1 - 2026-12-09T04:20:01+00:00

- Reason: v1.1: add top-level status: pending_team_signoff (evaluation refuses until 'approved'); record the hard LLM training-cutoff ceiling 2025-07-23 for every LLM that sees held-out events. No thresholds changed.
- Previous: v1.0 `dd1aa5744387` -> `8023ae030413`
- No evaluation runs existed at amendment time.

## v1.2 - 2026-12-10T07:55:45+00:00

- Reason: v1.2: set global.llm_training_cutoff.value = 2024-08-31, the latest documented cutoff of the configured models (llama3.1:8b Dec 2023; gemma3:12b Aug 2024); 82 UAE held-out events remain. Status stays pending_team_signoff. No thresholds changed.
- Previous: v1.1 `8023ae030413` -> `2b15709ed220`
- No evaluation runs existed at amendment time.

## v1.3 - 2026-12-10T08:55:01+00:00

- Reason: v1.3: Devil's Advocate model gemma3:12b -> gemma3:4b (same Gemma 3 model card, same documented cutoff Aug 2024, same vendor Google). Reason: gemma3:12b failed to load on the 16 GB build machine (out of memory). llm_training_cutoff stays 2024-08-31; status stays pending_team_signoff; no thresholds changed.
- Previous: v1.2 `2b15709ed220` -> `a18fdb9fb47e`
- No evaluation runs existed at amendment time.

## v1.4 - 2026-12-13T08:46:27+00:00

- Reason: v1.4: remove the H5 regulatory_fit blocker on data-residency failures. The CBUAE C 1/2026 article index was verified against the primary Rulebook text on 13 Dec 2026: data residency is Art. 8.9 only; Art. 17 is Enforcement & Sanctions, so there is no 8.9-vs-17 split. Data-residency failures are now scored like any other article. Status stays pending_team_signoff; no metric, threshold or comparator changed.
- Previous: v1.3 `a18fdb9fb47e` -> `2da973ea5947`
- No evaluation runs existed at amendment time.

## v1.5 - 2026-12-14T12:50:06+00:00

- Reason: v1.5: (1) name the pinned MT model for H1 translate-train: Helsinki-NLP/opus-mt-zh-en revision cf109095 (CC-BY-4.0), before any translation run; (2) H2 UAE line: 95 UAE amounts after the document pass (was 13), still descriptive only; (3) gold labels: failure-path code list v1 and annotation guidelines named, set-field kappa defined; (4) US dev subset allocation fixed at 60 per regulator, seed 42. Status stays pending_team_signoff; no metric, threshold or comparator changed.
- Previous: v1.4 `2da973ea5947` -> `30235bd7d800`
- No evaluation runs existed at amendment time.

## v1.6 - 2026-12-14T16:23:09+00:00

- Reason: v1.6: (1) H2 UAE line: 176 UAE amounts after ADGM FSRA enforcement notices were collected (87 actions, 81 amounts read from the FSRA's own notices, every amount hand-checked); 49 FSRA amounts are CRS/FATCA tax-reporting penalties, reported as a separate stratum; still descriptive only and test-only (L3). (2) The UAE gold queue grows from 245 to 332 actions (FSRA added); the labelling procedure is unchanged. Status stays pending_team_signoff; no metric, threshold or comparator changed.
- Previous: v1.5 `30235bd7d800` -> `2ec765732e73`
- No evaluation runs existed at amendment time.

## v1.6 (hash method only) - 2026-12-14T20:36:28+00:00

- Reason: Hash method only: the lock now hashes preregistration.yaml with line endings normalised to LF, so it verifies on every teammate's machine whatever git core.autocrlf does (the raw-byte hash differed between CRLF and LF checkouts of identical content). Content, version 1.6 and status pending_team_signoff are unchanged.
- Content, version and status UNCHANGED (verified: the file matches the locked v1.6 `2ec765732e73` byte-for-byte up to line endings).
- Hash: raw bytes `2ec765732e73` -> sha256 of the file with CRLF -> LF `35f8360846da`
- No evaluation runs existed at the time.
