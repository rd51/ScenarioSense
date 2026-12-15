# Data card - ScenarioSense UAE event table

Generated 2026-12-14T22:31:11+00:00 by `scenariosense.data.data_card`
(build `normalise_v1`, weak labels `weak_keyword_v1`).
`data/processed/events.parquet` SHA-256 `01b27465caf61d244fc28527872faea480c27aa7c2ce3656d71ed4d89de443ee` - 21,852 rows
(21,211 enforcement actions). Every number below is computed from the files, not typed in.

## 1. What one row is

One public regulatory or enforcement action, mapped to the common schema (`entity, entity_type, regulator,
action_date, basel_L1_label, amount, currency, description, source_url`) plus provenance and quality columns
(see `src/scenariosense/data/schema.py`). **A penalty is a proxy for an operational loss, not the loss itself.**
It mostly reflects conduct and AML failures (Basel CPBP). Every result built on this table has to state that scope.

## 2. Coverage by source

| Regulator | Jurisdiction | Transfer role | Rows | Enforcement | From | To | Date precision | Named party | Has amount | Weak L1 label | Thin text | Row URL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CBUAE | UAE | UAE: retrieval + test only | 61 | 57 | 2019-11-18 | 2026-10-30 | day | 23% | 27 | 2% | 98% | press_release 57 |
| DFSA | UAE-DIFC | UAE: retrieval + test only | 142 | 142 | 2006-10-01 | 2026-10-01 | month | 95% | 68 | 0% | 100% | document 142 |
| FSRA | UAE-ADGM | UAE: retrieval + test only | 87 | 87 | 2019-04-14 | 2026-05-11 | day | 99% | 81 | 29% | 0% | document 87 |
| VARA | UAE-Dubai-VARA | UAE: retrieval + test only | 46 | 46 | 2024-08-23 | 2026-07-24 | day | 100% | 0 | 100% | 0% | listing_page 46 |
| FinCEN | US | US: training domain | 120 | 120 | 1999-04-23 | 2026-10-13 | day | 100% | 109 | 100% | 100% | document 120 |
| FRB | US | US: training domain | 2898 | 2261 | 1989-09-25 | 2026-11-16 | day | 100% | 362 | 0% | 100% | press_release 1681, listing_page 528, document 52 |
| OCC | US | US: training domain | 6074 | 6074 | 1987-02-11 | 2026-10-23 | day | 100% | 2115 | 15% | 75% | listing_page 4198, document 1876 |
| CFPB | US | US: training domain | 386 | 386 | 2012-07-17 | 2025-08-21 | day | 100% | 152 | 10% | 0% | press_release 386 |
| SEC | US | US: training domain | 12038 | 12038 | 1995-09-20 | 2026-12-08 | day | 100% | 0 | 0% | 100% | press_release 12038 |

*Thin text* = the source names the party and the action but not the conduct, so no label can be read from it.
*Weak L1 label* = share of enforcement rows a keyword rule could label from published conduct text only.

## 3. Raw inputs

| File | Method | Collected | Rows | SHA-256 |
|---|---|---|---|---|
| cbuae_enforcement.csv | manual scrape via Chrome (team, Data Sprint 1) | 2026-11-26 | 61.0 | 2419aebcaf26... |
| dfsa_regulatory_actions.csv | manual scrape via Chrome (team, Data Sprint 1) | 2026-11-26 | 147.0 | 0744cf7a9a74... |
| vara_enforcement.csv | manual scrape via Chrome (team, Data Sprint 1) | 2026-11-26 | 46.0 | 5a6c644fb8bc... |
| fincen_enforcement.csv | manual scrape via Chrome (team, Data Sprint 1) | 2026-11-26 | 120.0 | e7c3a6cfa927... |
| fed_enforcement_actions.csv | collector:fed_enforcement_actions | 2026-12-09 | 2900.0 | a765476a5804... |
| fdic_failures.csv | collector:fdic_failures | 2026-12-09 | 4120.0 | 5aedc35d8356... |
| cfpb_enforcement_actions.csv | collector:cfpb_enforcement_actions | 2026-12-09 | 386.0 | e5f84dcf34df... |
| occ_paged_scrape.csv | collector:occ_links (paged HTML scrape) | 2026-12-09 | 3100.0 | e9d6313ad34f... |
| occ_enforcement_actions.csv | collector:occ (site CSV export) | 2026-12-09 | 6074.0 | d35cb9e8e0bb... |
| sec_litigation_releases.csv | collector:sec_litigation_releases | 2026-12-09 | 12038.0 | 6f2ff9fcaabf... |
| macro_fred.csv | collector:macro_fred | 2026-12-12 | 37944.0 | 66b7f3529554... |
| macro_eia.csv | collector:macro_eia | 2026-12-12 | 20348.0 | ac8dbc75cc0e... |
| data_gpr_export.xls | collector:macro (file as downloaded) | 2026-12-12 |  | 78b4329f756f... |
| data_gpr_daily_recent.xls | collector:macro (file as downloaded) | 2026-12-12 |  | a8e3a6566dde... |
| macro_gpr_monthly.csv | collector:macro_gpr_monthly | 2026-12-12 | 3521.0 | f2fdf9d716c3... |
| macro_gpr_daily.csv | collector:macro_gpr_daily | 2026-12-12 | 45948.0 | c935b6e90777... |
| nyfed_allmonth.xls | collector:macro (file as downloaded) | 2026-12-12 |  | 518e54973273... |
| macro_nyfed_recprob.csv | collector:macro_nyfed_recprob | 2026-12-12 | 815.0 | ad00abfc0217... |
| macro_imf_weo.csv | collector:macro_imf_weo | 2026-12-12 | 588.0 | f511dc748c2f... |
| news_gdelt_timeline.csv | collector:news_gdelt_timeline | 2026-12-14 | 132.0 | 6802e1acd7bb... |
| news_gdelt_articles.csv | collector:news_gdelt_articles | 2026-12-14 | 33.0 | 73678995be5d... |
| cbuae_press_releases.csv | documents:index_cbuae | 2026-12-14 | 61.0 | c28f773e53e8... |
| _index.csv | documents:fetch | 2026-12-14 | 138.0 | d297599c136e... |
| _index.csv | documents:fetch | 2026-12-14 | 61.0 | a5c648a24b35... |
| adgm_fsra_regulatory_actions.csv | collector:adgm_fsra_regulatory_actions | 2026-12-14 | 87.0 | 306f3c8f93a5... |
| news_gdelt_events_daily.csv | collector:news_gdelt_events_daily | 2026-12-15 | 29873.0 | f1aef4ae9cd0... |

All US enforcement sources in scope are present (FRB, OCC, CFPB, FinCEN, SEC).
SEC needs `SEC_CONTACT_EMAIL` (SEC fair-access policy) and is run deliberately by the user. The Google News
stream (`ssense_streamB_news_mena.csv`, 1,076 headlines per the inventory) is listed as scraped but is **not on disk**.

## 4. Amounts (severity data)

| Regulator | Penalty actions | With penalty amount | Missing amount | Aggregate (multi-party) | Median penalty USD | Max penalty USD | Total penalty USD | Restitution amounts (kept apart) |
|---|---|---|---|---|---|---|---|---|
| CBUAE | 35 | 25 | 10 | 3 | 953,632 | 54,458,816 | 168,578,411 |  |
| DFSA | 3 | 1 | 2 | 0 | 167,500 | 299,300,000 | 477,624,959 |  |
| FSRA | 0 | 0 | 0 | 0 | 10,000 | 3,600,000 | 13,881,038 |  |
| VARA | 45 | 0 | 45 | 0 |  |  |  |  |
| FinCEN | 0 | 0 | 0 | 0 | 1,000,000 | 3,400,000,000 | 9,213,612,350 |  |
| FRB | 424 | 362 | 62 | 13 | 17,325 | 508,000,000 | 6,816,371,890 |  |
| OCC | 1903 | 1883 | 20 | 0 | 5,000 | 750,000,000 | 8,755,144,270 | 232 (USD 2,891m) |
| CFPB | 1 | 1 | 0 | 0 | 1,950,000 | 148,000,000 | 1,095,895,668 |  |
| SEC | 0 | 0 | 0 | 0 |  |  |  |  |

- UAE: **176 monetary amounts** (CBUAE document 14, CBUAE title 13, DFSA document 68, FSRA document 81);
  USD 660.1m in total; 3 cover several
  parties at once, so 173 are single-party amounts. Document amounts are read
  from the operative sentence of the regulator's own notice (section 12). UAE severity is **exploratory only**, and
  UAE amounts never fit a tail (L3).
- VARA publishes no amounts in its listing and links no documents.
- `amount_usd`: AED / 3.6725 (official peg); USD as published. **Nominal, not inflation-adjusted.** H2 is
  pre-registered on CPI-adjusted amounts (needs FRED).

## 5. Basel L1 labels

**Weak labels (`weak_keyword_v1`) on enforcement rows** - a starting point for annotation, never a test label:

| Basel L1 | UAE | US |
|---|---|---|
| CPBP - Clients, Products & Business Practices | 61 | 618 |
| DPA - Damage to Physical Assets | 0 | 71 |
| EDPM - Execution, Delivery & Process Management | 11 | 0 |
| EF - External Fraud | 0 | 102 |
| EPWS - Employment Practices and Workplace Safety | 0 | 4 |
| IF - Internal Fraud | 0 | 274 |
| (unlabelled) | 260 | 19810 |

Which rule produced them:

| Rule fired | Rows |
|---|---|
| cpbp_market_conduct | 293 |
| if_embezzlement | 274 |
| cpbp_aml_sanctions | 224 |
| source_fincen_bsa_aml | 120 |
| ef_external_fraud | 102 |
| dpa_physical_damage | 71 |
| cpbp_unlicensed_activity | 42 |
| edpm_reporting | 11 |
| epws_employment | 4 |

**P-COLD gold labels** (1,299 Chinese news items; seeded 85/15 split for model selection only):

| Basel L1 | rows | share | train | val |
|---|---|---|---|---|
| IF - Internal Fraud | 696 | 53.6% | 592 | 104 |
| EF - External Fraud | 438 | 33.7% | 372 | 66 |
| EDPM - Execution, Delivery & Process Management | 99 | 7.6% | 84 | 15 |
| DPA - Damage to Physical Assets | 26 | 2.0% | 22 | 4 |
| CPBP - Clients, Products & Business Practices | 21 | 1.6% | 18 | 3 |
| BDSF - Business Disruption and System Failures | 13 | 1.0% | 11 | 2 |
| EPWS - Employment Practices and Workplace Safety | 6 | 0.5% | 5 | 1 |

> **Label shift (H1 risk).** P-COLD is 87% internal/external fraud and only 1.6% CPBP, while 61 of the weakly-labelled UAE actions are CPBP (conduct/AML/licensing). A classifier trained mainly on P-COLD will see few examples of the UAE's dominant class. The pre-registration's H1 informativeness rule covers this.

## 6. Exposure mix

**CBUAE institution mix (feeds S1 reweighting):** documented vs. what the data supports.

| Scraper category | documented (spec §1A.1) | scraper label (enforcement rows) |
|---|---|---|
| Bank | 9 | 9 |
| Exchange house | 25 | 25 |
| Finance company | 0 | 4 |
| Foreign bank branch | 0 | 5 |
| Insurer | 12 | 12 |
| Other | 0 | 1 |
| Payments/other | 0 | 1 |

Re-derived from titles (this build; multi-party actions listed as `a;b`):

| entity_type | actions |
|---|---|
| exchange_house | 24 |
| bank | 9 |
| insurer | 5 |
| finance_company | 4 |
| foreign_bank_branch | 4 |
| insurance_broker | 4 |
| takaful_insurer | 2 |
| individual | 1 |
| brokerage | 1 |
| hawala_provider | 1 |
| insurance_agent | 1 |
| insurer;bank | 1 |

**Harmonised sector mix (enforcement rows)** - the variable the H4 importance weights use:

| entity_sector | UAE | US |
|---|---|---|
| banking | 26 | 4373 |
| banking_services | 0 | 10 |
| casino_gaming | 0 | 15 |
| finance_company | 4 | 190 |
| individual | 77 | 4075 |
| insurance | 13 | 0 |
| money_transfer_fx | 25 | 57 |
| multiple | 1 | 2 |
| other | 61 | 1 |
| professional_services | 6 | 0 |
| securities_investment | 73 | 12045 |
| unknown | 0 | 106 |
| virtual_assets | 46 | 5 |

## 7. `can_validate`, cutoff sensitivity and the readiness matrix

`can_validate` = True iff >= 30 held-out post-cutoff events with known outcomes (CLAUDE.md §8). It depends on the LLM training cutoff, set to **2024-08-31** (`LLM_TRAINING_CUTOFF`; pre-registered in `prereg/preregistration.yaml` as the latest documented cutoff of the configured models, `config/llm_models.yaml`).

| LLM training cutoff | UAE post-cutoff events | CBUAE | DFSA | VARA | FSRA | can_validate (>= 30) |
|---|---|---|---|---|---|---|
| 2024-06-30 | 145 | 32 | 13 | 46 | 54 | yes |
| **2024-08-31 (configured)** | 135 | 28 | 12 | 42 | 53 | yes |
| 2024-12-31 | 110 | 26 | 8 | 41 | 35 | yes |
| 2025-03-31 | 82 | 25 | 8 | 20 | 29 | yes |
| 2025-06-30 | 53 | 15 | 8 | 13 | 17 | yes |
| 2025-09-30 | 27 | 2 | 8 | 10 | 7 | NO |
| 2025-12-31 | 21 | 1 | 7 | 10 | 3 | NO |
| 2026-03-31 | 16 | 1 | 5 | 8 | 2 | NO |
| 2026-06-30 | 5 | 1 | 3 | 1 | 0 | NO |

> **The UAE stays Tier A only if the latest LLM training cutoff is on or before 2025-09-14.** UAE data runs to 2026-10-30; the CBUAE stream thins out after Aug 2025. Choosing a later-cutoff model needs more UAE events or a later evaluation date.

Readiness matrix at the configured cutoff 2024-08-31 (jurisdictions with < 30 events in total cannot validate under any cutoff). Non-UAE ratings are provisional:

| jurisdiction | exposure | regulatory | evidence | ratings_provisional | enforcement_actions | can_validate | tier |
|---|---|---|---|---|---|---|---|
| United Arab Emirates | Full | Full | Full | False | 332 | True | A · Reference |
| Saudi Arabia | Partial | Partial | Partial | True | 0 | False | B · Deploy-only |
| Qatar | Partial | Full | None | True | 0 | False | B · Deploy-only |
| Bahrain | Partial | Full | None | True | 0 | False | B · Deploy-only |
| Kuwait | Partial | Full | None | True | 0 | False | B · Deploy-only |
| Oman | None | Partial | None | True | 0 | False | C · Declared |

## 8. Data-quality findings

- **Exact duplicate raw rows dropped:** {'DFSA': 5, 'FRB': 2} (identical in every listed field; likely infinite-scroll repeats).
- **Possible duplicates kept and flagged** (same party, date, action; different document): {'CFPB': 4, 'DFSA': 3, 'FRB': 2, 'FinCEN': 2, 'OCC': 215, 'SEC': 67}.
- **CBUAE document links untrusted:** 5 of 61 rows had a `document_url`, and each points at an unrelated CBUAE document (enforcement policy, GAC manual, insurance grievance, notice 1175/2022, sanctions list) - the old scraper paired page PDFs to rows by position. Kept in `source_url_raw`; `source_url` = the enforcement listing page.
- **Non-enforcement rows on enforcement pages:** 641 (CBUAE 4, FRB 637) - CBUAE guidance/summit news; Fed Section 19 letters (consents to employ people with convictions) and terminations. Kept, flagged `is_enforcement = False`, excluded from labels and counts.
- **Scraper entity types corrected** (CBUAE): e.g. an insurance company's branch was typed 'Foreign bank branch'; '5 banks and 2 insurance companies' was typed 'Insurer'. Raw value kept in `quality_flags`.
- **Float artefact fixed:** CBUAE `4099999.9999999995` -> 4,100,000 (the title says AED 4.1 million).
- **Batch publication dates:** VARA published 10 actions on 2025-01-02 and 10 on 2025-03-13 - publication batching, not event clustering (handled in H3's pre-registered tie rule).
- **DFSA dates are month-only** (stored as the 1st of the month, `date_precision = month`).
- **OCC rows come from the site's own CSV export** (6,074 records). The paged HTML search fails on deep pages (time-outs, then a redirect to a 404 page at page 32 of 61), so an earlier paged collection silently stopped at 3,100 rows; the export replaced it. The export has no document links: 1,876 rows got a verified PDF link from the partial paged scrape; 4,198 point at the OCC search page, and 1,795 of those carry a pattern-derived PDF link in `source_url_raw` only, flagged unverified (the pattern is right for ~97% of scraped rows, not all).
- **OCC restitution kept apart from penalties:** 232 'C&D requiring restitution' rows carry amounts (USD 2.89bn, e.g. the 2013 foreclosure-review payments). They are `amount_kind = restitution`, not penalties, and are excluded from penalty severity statistics.
- **Fed amount parsing:** the Action field mixes formats ('$5,000,000', '$54.75 million', '87,500' with no '$'). All are parsed; 13 amounts are shared 'collectively with' another party and marked aggregate. Amendments, modifications and interlocutory orders change existing orders and are not counted as new enforcement actions.

All row-level flags:

| flag | regulator | rows |
|---|---|---|
| 10000.00) | CFPB | 1 |
| 10000000.00) | CFPB | 1 |
| 1750000.00) | CFPB | 2 |
| 20000000.00) | CFPB | 1 |
| 25000.00) | CFPB | 1 |
| 29280829.20) | FinCEN | 1 |
| 3000000.00) | CFPB | 1 |
| 3262244.00 | CFPB | 1 |
| 33276264.00) | CFPB | 1 |
| 37294250.00) | CFPB | 1 |
| 40000000.00) | CFPB | 1 |
| 40500000.00) | CFPB | 1 |
| 4400000.00) | CFPB | 2 |
| 450000.00) | FinCEN | 1 |
| 45000000.00) | CFPB | 2 |
| 450001.00 | CFPB | 1 |
| 45817452.00) | CFPB | 1 |
| 493000.00) | CFPB | 1 |
| 5000000.00) | CFPB | 1 |
| 75000.00) | FinCEN | 1 |
| ambiguous_weak_label | OCC | 195 |
| amount_confirmed_by_document | CBUAE | 13 |
| amount_confirmed_by_document | CFPB | 1 |
| amount_from_document | CFPB | 151 |
| amount_from_document | FinCEN | 109 |
| amount_in_release_not_extracted | SEC | 12038 |
| amount_not_published_in_listing | VARA | 45 |
| amount_see_order_document | OCC | 2 |
| amount_shared_with_other_parties | FRB | 13 |
| batch_publication_date | VARA | 20 |
| derived_pdf_url_unverified | OCC | 1795 |
| document_amount_not_carried | CBUAE | 1 |
| document_amount_not_carried | DFSA | 5 |
| document_amount_not_carried | FSRA | 2 |
| document_date_typo_resolved | CBUAE | 1 |
| document_multiple_entities_total | CBUAE | 4 |
| document_multiple_penalty_amounts | CFPB | 18 |
| document_multiple_penalty_amounts | FinCEN | 3 |
| document_ocr_text | DFSA | 7 |
| document_ocr_text | FSRA | 5 |
| document_text_available | CBUAE | 60 |
| document_text_available | DFSA | 138 |
| document_text_available | FSRA | 87 |
| document_url_shared_with_another_row | DFSA | 10 |
| kept_2026-10-30) | CBUAE | 1 |
| multiple_amounts_in_action | FRB | 1 |
| no_penalty_amount_in_document | CFPB | 215 |
| no_penalty_amount_in_document | FinCEN | 8 |
| no_row_document | OCC | 4198 |
| no_row_url | FRB | 528 |
| not_an_enforcement_action | CBUAE | 4 |
| not_an_enforcement_action | FRB | 637 |
| not_bank_specific | SEC | 12038 |
| party_type_inferred | DFSA | 23 |
| party_type_inferred | FSRA | 5 |
| possible_duplicate | CFPB | 4 |
| possible_duplicate | DFSA | 3 |
| possible_duplicate | FRB | 2 |
| possible_duplicate | FinCEN | 2 |
| possible_duplicate | OCC | 215 |
| possible_duplicate | SEC | 67 |
| scraper_entity_type=Bank | CBUAE | 9 |
| scraper_entity_type=Exchange house | CBUAE | 25 |
| scraper_entity_type=Finance company | CBUAE | 4 |
| scraper_entity_type=Foreign bank branch | CBUAE | 5 |
| scraper_entity_type=Insurer | CBUAE | 12 |
| scraper_entity_type=Other | CBUAE | 5 |
| scraper_entity_type=Payments/other | CBUAE | 1 |
| sector_from_name_heuristic | DFSA | 36 |
| sector_from_name_heuristic | FSRA | 43 |
| sector_from_name_heuristic | FinCEN | 5 |
| sector_from_text_heuristic | CFPB | 290 |
| sector_missing_in_source | FinCEN | 11 |
| source_scale_conflict | CFPB | 1 |
| subject_to_appeal | FSRA | 2 |
| tax_reporting_penalty | FSRA | 50 |

## 9. Honest constraints (CLAUDE.md §7), quantified

1. **Penalties are not losses.** They are a conduct/AML proxy; 60%
   of the weakly-labelled enforcement rows are CPBP.
2. **Only 176 UAE amounts** (173 single-party; 49 are
   ADGM FSRA CRS/FATCA tax-reporting penalties, a separate stratum). No UAE loss-distribution claim is made.
3. **VARA: 44 of 46** actions involve unlicensed activity, i.e. licensing breaches rather than
   operational failures.
4. **UAE precedent corpus:** the spec says 254 (CBUAE, DFSA, VARA); ADGM FSRA (87 listed) was added 14 Dec 2026. This build has 336 rows after
   dropping 7 exact duplicates, of which **332 are distinct enforcement actions**.
5. **US row counts** (previously "TBC"): FinCEN 120, FRB 2,261, OCC 6,074, CFPB 386, SEC 12,038
   enforcement rows in this build.
6. **Text is thin for most rows** (90% of enforcement rows).
   Gold labels, failure paths and article mappings need the regulators' own documents.
7. **No synthetic rows.** `is_synthetic` is False on every row; `data/synthetic/` is empty.

## 10. Context table (not events)

FDIC failures: 4,120 bank failures/assistance transactions, 1934-04-19 to 2026-11-27, stored separately in `data/processed/context_fdic_failures.parquet`. A bank failure is not an enforcement action and never enters the event table.

## 11. Macro covariates and news

As-of panel `data/processed/covariates_daily.parquet` (15,321 days, 1985-01-01 to 2026-12-12) and `covariates_monthly.parquet`; spec `config/covariates.yaml` v1. A value appears only from the date it could have been known (lag rules are conservative assumptions, not sourced release calendars). Values are today's vintage. Columns with real_time = no (USREC is dated by the NBER after the fact; IMF figures are revised) must not be Kind-2 leading indicators. IMF projection years are dropped.

| column | source | freq | first | last | obs | real_time | lag rule |
|---|---|---|---|---|---|---|---|
| CPIAUCSL | fred | monthly | 1947-01-01 | 2026-11-01 | 958 | yes | month_end_plus_1m |
| GPR | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| GPRA | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| GPRC_EGY | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| GPRC_ISR | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| GPRC_SAU | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| GPRC_TUR | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| GPRD | gpr_daily | daily | 1985-01-01 | 2026-12-07 | 15316 | yes | daily_1d |
| GPRD_ACT | gpr_daily | daily | 1985-01-01 | 2026-12-07 | 15316 | yes | daily_1d |
| GPRD_THREAT | gpr_daily | daily | 1985-01-01 | 2026-12-07 | 15316 | yes | daily_1d |
| GPRT | gpr_monthly | monthly | 1985-01-01 | 2026-11-01 | 503 | yes | month_end_plus_1m |
| NGDP_RPCH_ARE | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| NGDP_RPCH_BHR | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| NGDP_RPCH_KWT | imf | annual | 1982-12-31 | 2025-12-31 | 44 | **no** | imf_annual |
| NGDP_RPCH_OMN | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| NGDP_RPCH_QAT | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| NGDP_RPCH_SAU | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| NYFED_RECPROB | nyfed | monthly | 1960-01-31 | 2027-11-30 | 815 | yes | nyfed_12m |
| PCPIPCH_ARE | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| PCPIPCH_BHR | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| PCPIPCH_KWT | imf | annual | 2014-12-31 | 2025-12-31 | 12 | **no** | imf_annual |
| PCPIPCH_OMN | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| PCPIPCH_QAT | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| PCPIPCH_SAU | imf | annual | 1980-12-31 | 2025-12-31 | 46 | **no** | imf_annual |
| RBRTE | eia | daily | 1987-05-20 | 2026-12-08 | 10038 | yes | eia_7d |
| RWTC | eia | daily | 1986-01-02 | 2026-12-08 | 10310 | yes | eia_7d |
| STLFSI4 | fred | weekly | 1993-12-31 | 2026-12-04 | 1719 | yes | weekly_7d |
| T10Y2Y | fred | daily | 1976-06-01 | 2026-12-11 | 12629 | yes | daily_1d |
| T10Y3M | fred | daily | 1982-01-04 | 2026-12-11 | 11238 | yes | daily_1d |
| USREC | fred | monthly | 1854-12-01 | 2026-11-01 | 2064 | **no** | month_end_plus_1m |
| VIXCLS | fred | daily | 1990-01-02 | 2026-12-10 | 9336 | yes | daily_1d |

**GDELT DOC 2.0 news (UAE-based outlets)** - candidate signals for the News & Early Warning sensor, never a source for a number. The API only searches the last 3 months, so this covers the runs made so far; history accumulates only by re-running `collect gdelt` at least every 3 months.

| query_id | first | last | intervals | articles | article_list_rows |
|---|---|---|---|---|---|
| uae_aml_sanctions | 2026-09-20 | 2026-12-13 | 67 | 14 | 14 |
| uae_regulator_action | 2026-09-20 | 2026-12-10 | 65 | 1 | 0 |

Last GDELT run 2026-12-14T06:03:24+00:00: 1 response(s) fetched, 0 from cache, 9 failed - first error: `RuntimeError: https://api.gdeltproject.org/api/v2/doc/doc: failed after 5 tries (HTTP 429)`.

## 12. UAE decision documents

| Regulator | Rows | Distinct documents | Readable text (>=500 chars) | via OCR | With imposed amount | Amount without review flag |
|---|---|---|---|---|---|---|
| CBUAE | 61 | 61 | 61 | 0 | 28 | 23 |
| DFSA | 147 | 138 | 136 | 41 | 71 | 67 |
| FSRA | 87 | 87 | 87 | 5 | 83 | 79 |

**Pre-registered pilot (20 DFSA notices): amount yield 0.30 -> NO-GO** (rule: GO if >= 0.50). Under the 1 Dec plan, NO-GO means the UAE part is a precedent library plus a small-sample check.

Every amount keeps its operative sentence (`evidence`) and its `rule`; cases a human must decide are in `review_flags`. Amounts are penalties (a loss proxy), USD (DFSA) and AED (CBUAE), test-only (L3). `build-events` carries an amount into the event table (amount_source='document') only when it is not flagged suspended / appeal / per-entity / same action, and once per document; every other case leaves a `document_amount_not_carried(...)` flag. CBUAE rows now point at their own press-release PDF. The gold queue's `document_text_file` column gives annotators the decision text. Hand-check and post-hoc changes: `reports/document_pass_2026-12-14.md`. VARA rows link no documents (not covered).

## 13. Data gaps closed on 14 Dec 2026, and what is left

**US civil-penalty amounts read from the regulators' own documents** (`amounts extract`, rules in `config/us_amounts.yaml`; post-hoc rule changes are listed there with the first-pass precision). A document with several distinct penalties gets no amount, only a flag. Hand-check sheet: `reports/us_amounts_handcheck.md`. SEC releases are fetched by the user (fair-access User-Agent carries their contact details): `python -m scenariosense amounts fetch sec`.

| regulator | documents | with_amount | multiple_penalties | source_scale_conflict |
|---|---|---|---|---|
| CFPB | 386 | 152 | 18 | 1 |
| FinCEN | 120 | 109 | 3 | 0 |
| SEC | 12036 | 2678 | 763 | 4 |

**P-COLD machine translation** (Helsinki-NLP/opus-mt-zh-en @ cf109095, pinned in prereg v1.5): 728 of 1299 items translated; run in progress (`translate pcold` resumes).

**GDELT 1.0 daily Events (bulk files, no key)** - GCC country-day aggregates by DATEADDED (no look-ahead): 2013-04-01 to 2026-12-13, 4,979 days, 29,873 rows, countries ARE, BHR, KWT, OMN, QAT, SAU. Candidate signals only, never a number on a card. The DOC 2.0 API still answers 429, so article-level history stays thin.

**Gold-labelling kit**: UAE queue 332 actions (DFSA 142, FSRA 87, CBUAE 57, VARA 46), 0 labelled so far; US dev queue 300 actions (60 per regulator, seed 42). Codes `config/annotation/failure_paths_v1.yaml`, guidelines `data/annotation/GUIDELINES.md` (both drafts pending team review); workflow `python -m scenariosense annotate export|import|check|agreement|finalise`.

## 14. Next data tasks

- **SEC amounts (user step):** `python -m scenariosense amounts fetch sec`, then `amounts extract` and `build-events`.
  12,038 SEC rows have no amount until then.
- **Gold annotation (team):** two annotators on the UAE queue, then agreement + adjudication + `annotate finalise`.
  The failure-path codes, guidelines and US dev queue are drafts awaiting team review.
- **MT spot-check (bilingual reader):** `reports/mt_spotcheck.md` once the translation run finishes.
- Weak Basel labels still run on titles only; DL-1 and the baselines should read the document text instead.
- News: the GDELT DOC API is rate-limited (429); article-level history needs re-running `collect gdelt` every 3 months.
- CBUAE C 1/2026: confirm the issue date and Notice 4047 against a primary source.
