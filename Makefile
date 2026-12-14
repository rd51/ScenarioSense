# ScenarioSense UAE - common commands.
# Every target wraps `python -m scenariosense ...`, so on Windows without `make` run the command shown
# in the README instead (identical behaviour).

PY ?= .venv/Scripts/python.exe
ifeq ($(OS),)
PY ?= .venv/bin/python
endif
SS = $(PY) -m scenariosense

.PHONY: help venv install env import collect collect-sec events pcold card gcc prereg-lock prereg-verify \
        prereg-render phase1 test lint clean

help:
	@echo "venv | install | env | import | collect | collect-sec | events | pcold | card | gcc"
	@echo "prereg-lock | prereg-verify | prereg-render | phase1 | test | lint | clean"

venv:            ## project venv that reuses the global scientific stack
	python -m venv .venv --system-site-packages

install:         ## editable install of the package (+ dev tools)
	$(PY) -m pip install -e ".[dev]"

env:             ## which settings are set (never prints secrets)
	$(SS) check-env

import:          ## copy hand-scraped CSVs + P-COLD into data/ (copy, never move)
	$(SS) import-raw

collect:         ## US collectors: Fed, OCC (slow, resumable), FDIC (context), CFPB
	$(SS) collect fed occ fdic cfpb

collect-sec:     ## SEC litigation releases - sends SEC_CONTACT_EMAIL in the User-Agent (SEC policy)
	$(SS) collect sec

events:          ## data/raw -> data/processed/events.parquet
	$(SS) build-events

pcold:           ## P-COLD train.xlsx -> data/processed/pcold_train.parquet
	$(SS) load-pcold

card:            ## data/data_card.md
	$(SS) data-card

gcc:             ## readiness matrix (pass CUTOFF=YYYY-MM-DD to evaluate can_validate)
	$(SS) gcc $(if $(CUTOFF),--cutoff $(CUTOFF),)

prereg-lock:
	$(SS) prereg lock

prereg-verify:
	$(SS) prereg verify

prereg-render:
	$(SS) prereg render

phase1:          ## import -> events -> P-COLD -> annotation queue -> data card -> MLflow data run
	$(SS) phase1

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

clean:           ## caches only - never data/, mlruns/ or secrets/
	rm -rf .pytest_cache .ruff_cache src/scenariosense/__pycache__ src/scenariosense/*/__pycache__ tests/__pycache__
