import datetime as dt

import pytest

from scenariosense.llm_registry import ModelCutoffError, ModelEntry, load_registry, require_llm_cutoffs

MAX = dt.date(2025, 7, 23)
TODAY = dt.date(2026, 12, 9)


def _e(id_, cutoff, vendor="V", status="available", **kw):
    return ModelEntry(id=id_, provider="p", vendor=vendor, claimed_training_cutoff=cutoff,
                      source_url="https://example.org/card", checked_on=TODAY, status=status, **kw)


def test_registry_entries_are_sourced():
    reg = load_registry()
    assert reg, "config/llm_models.yaml is empty"
    for e in reg.values():
        assert e.source_url.startswith("https://") and e.checked_on
        assert e.cutoff_wording, f"{e.id}: record the vendor's wording"


@pytest.mark.parametrize("cutoff,ok", [
    ("2025-07-23", True), ("2025-07-24", False),
    ("2025-06", True),              # read as 2025-06-30
    ("2025-07", False),             # read as 2025-07-31 > max (the Claude Haiku 4.5 case)
    ("unknown", False),
])
def test_cutoff_rule(cutoff, ok):
    assert (_e("m", cutoff).problem(MAX, TODAY) is None) is ok


def test_rerouted_and_shut_down_are_refused():
    assert _e("m", "2024-01", status="rerouted", served_by="x").problem(MAX, TODAY)
    assert "not callable" in _e("m", "2024-01", status="restricted", notes="404").problem(MAX, TODAY)
    assert _e("m", "2024-01", status="deprecated", shutdown_date=dt.date(2026, 12, 1)).problem(MAX, TODAY)
    assert _e("m", "2024-01", status="deprecated", shutdown_date=dt.date(2027, 1, 14)).problem(MAX, TODAY) is None


@pytest.fixture
def reg():
    return {e.id: e for e in [_e("sensor", "2023-12", vendor="Meta"), _e("da", "2025-01", vendor="Google"),
                              _e("da-meta", "2023-03", vendor="Meta"), _e("late", "2026-03", vendor="Google"),
                              _e("unk", "unknown", vendor="Cohere")]}


def _settings(clean_env, **kw):
    return clean_env(_env_file=None, **kw)


def test_gate_passes_for_documented_early_models(clean_env, reg):
    ok = require_llm_cutoffs(_settings(clean_env, LOCAL_LLM_MODEL="sensor", DEVILS_ADVOCATE_MODEL="da"),
                             registry=reg, today=TODAY, preregistered=None)
    assert {r: e.id for r, e in ok.items()} == {"LOCAL_LLM_MODEL": "sensor", "DEVILS_ADVOCATE_MODEL": "da"}


@pytest.mark.parametrize("sensor,da,expect", [
    ("sensor", "late", "after LLM_TRAINING_CUTOFF_MAX"),
    ("unk", "da", "'unknown' is not allowed"),
    ("sensor", "not-registered", "not in config/llm_models.yaml"),
    ("sensor", "da-meta", "different vendor"),
    (None, "da", "LOCAL_LLM_MODEL"),
])
def test_gate_refuses(clean_env, reg, sensor, da, expect):
    s = _settings(clean_env, LOCAL_LLM_MODEL=sensor, DEVILS_ADVOCATE_MODEL=da)
    with pytest.raises(ModelCutoffError, match="Refusing to start") as e:
        require_llm_cutoffs(s, registry=reg, today=TODAY, preregistered=None)
    assert expect in str(e.value)


def test_gate_refuses_evaluation_cutoff_before_model_cutoff(clean_env, reg):
    s = _settings(clean_env, LOCAL_LLM_MODEL="sensor", DEVILS_ADVOCATE_MODEL="da", LLM_TRAINING_CUTOFF="2024-12-31")
    with pytest.raises(ModelCutoffError, match="earlier than the latest configured model cutoff"):
        require_llm_cutoffs(s, registry=reg, today=TODAY, preregistered=None)


def test_current_devils_advocate_setting_is_refused(clean_env):
    """gemini-4-hydrogen: documented knowledge cutoff March 2026, after the 2025-07-23 maximum."""
    s = _settings(clean_env, LOCAL_LLM_MODEL="llama3.1:8b", DEVILS_ADVOCATE_MODEL="gemini-4-hydrogen")
    with pytest.raises(ModelCutoffError, match="gemini-4-hydrogen"):
        require_llm_cutoffs(s, today=TODAY)


def test_real_registry_has_a_passing_pair(clean_env):
    s = _settings(clean_env, LOCAL_LLM_MODEL="llama3.1:8b", DEVILS_ADVOCATE_MODEL="gemma3:12b")
    assert len(require_llm_cutoffs(s, today=TODAY)) == 2


def test_restricted_devils_advocate_is_refused(clean_env):
    """gemini-2.5-flash-lite passes the cutoff but returned 404 for this project's key."""
    s = _settings(clean_env, LOCAL_LLM_MODEL="llama3.1:8b", DEVILS_ADVOCATE_MODEL="gemini-2.5-flash-lite")
    with pytest.raises(ModelCutoffError, match="not callable"):
        require_llm_cutoffs(s, today=TODAY)


def test_config_cutoff_must_match_preregistration(clean_env):
    """v1.2 pre-registers 2024-08-31; a different LLM_TRAINING_CUTOFF in secrets/.env is refused."""
    from scenariosense.llm_registry import prereg_cutoff
    pre = prereg_cutoff()
    if pre is None:
        pytest.skip("no pre-registered cutoff")
    ok = _settings(clean_env, LOCAL_LLM_MODEL="llama3.1:8b", DEVILS_ADVOCATE_MODEL="gemma3:12b",
                   LLM_TRAINING_CUTOFF=pre.isoformat())
    assert len(require_llm_cutoffs(ok, today=TODAY)) == 2
    bad = _settings(clean_env, LOCAL_LLM_MODEL="llama3.1:8b", DEVILS_ADVOCATE_MODEL="gemma3:12b",
                    LLM_TRAINING_CUTOFF="2025-06-30")
    with pytest.raises(ModelCutoffError, match="differs from the pre-registered"):
        require_llm_cutoffs(bad, today=TODAY)


def test_preregistered_cutoff_covers_configured_models(clean_env):
    from scenariosense.llm_registry import prereg_cutoff
    pre = prereg_cutoff()
    if pre is None:
        pytest.skip("no pre-registered cutoff")
    reg = {e.id: e for e in [_e("sensor", "2023-12", vendor="Meta"), _e("later", "2025-06", vendor="Google")]}
    s = _settings(clean_env, LOCAL_LLM_MODEL="sensor", DEVILS_ADVOCATE_MODEL="later")
    with pytest.raises(ModelCutoffError, match="pre-registered llm_training_cutoff"):
        require_llm_cutoffs(s, registry=reg, today=TODAY)          # reads the real v1.2 value
    assert require_llm_cutoffs(s, registry=reg, today=TODAY, preregistered=None)

