"""Classical baselines (S2 comparators). They define what 'better' means, so they are fixed before DL-1/2/3.

    text.py    H1  TF-IDF + linear SVM, Complement naive Bayes (translate-train)
    checklist.py H5 expert checklist: validate / freeze / apply the team-written instrument (content is the team's)
    tail.py    H2  unconditional GPD, GAM-GPD (xi constant, log sigma smooth in covariates), gbex (boosted trees), CPI adjustment
    counts.py  H3  homogeneous and log-linear non-homogeneous Poisson processes, batch ties
    mix.py     H4  UAE-only and US un-weighted mixes, and the importance-reweighted mix (the method under test)
    llm_text.py H1 LLM zero-/few-shot classifier
    single_llm.py H5/H6a/H6c single LLM card: no retrieval, no evidence gate
    raw_retrieval.py H5/H6a 'LLM + raw retrieval, no evidence gate': the single-LLM card plus the S3 card's sources

Hyperparameters, grids and seeds live in config/baselines.yaml (hashed into every fit). Nothing here reads
held-out data: fitting takes training data, prediction returns what the evaluation harness scores.
"""

from __future__ import annotations

import yaml

from .. import paths

CONFIG = paths.CONFIG_DIR / "baselines.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def config_sha256() -> str:
    from ..repro import sha256_text_file

    return sha256_text_file(CONFIG)
