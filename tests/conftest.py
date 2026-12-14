"""Shared fixtures. Tests that need built data skip (with a reason) when it is absent, so the suite runs on a
fresh clone; the in-memory frames built here are test fixtures, never written to data/."""

from __future__ import annotations

import hashlib

import pytest

from scenariosense import paths


def _fingerprint(p):
    """(size, mtime_ns, sha256) of a file, or None if absent. Reads only; never prints contents."""
    if not p.exists():
        return None
    st = p.stat()
    return st.st_size, st.st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="session", autouse=True)
def _secrets_env_is_never_written():
    """secrets/.env belongs to the user: code and tests may read it, never write it. Fails the run if it changed."""
    before = _fingerprint(paths.ENV_FILE)
    yield
    assert _fingerprint(paths.ENV_FILE) == before, "secrets/.env was modified during the test run - nothing may write it"


@pytest.fixture(scope="session")
def events():
    if not paths.EVENTS_PARQUET.exists():
        pytest.skip("data/processed/events.parquet not built - run `python -m scenariosense phase1`")
    from scenariosense.data.normalise import load_events

    return load_events()


@pytest.fixture(scope="session")
def pcold():
    if not paths.PCOLD_PARQUET.exists():
        pytest.skip("pcold_train.parquet not built - run `python -m scenariosense load-pcold`")
    import pandas as pd

    return pd.read_parquet(paths.PCOLD_PARQUET)


@pytest.fixture
def clean_env(monkeypatch):
    """Settings built in a test must not pick up the developer's real environment variables."""
    from scenariosense.config import Settings

    for k in Settings.model_fields:
        monkeypatch.delenv(k, raising=False)
    return Settings
