# data/synthetic/

Synthetic data lives **only** here, never in `data/raw/` or `data/processed/events.parquet`
(CLAUDE.md §2.6 and §12). Every synthetic row must carry `is_synthetic = True` and a generator name and seed.

Empty in Phase 1: no synthetic data has been generated. The event table's validator rejects any row with
`is_synthetic = True`.
