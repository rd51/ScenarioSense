import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from scenariosense import paths
from scenariosense.config import MissingSettingError


def test_missing_key_names_key_and_env_line(clean_env):
    s = clean_env(_env_file=None)
    with pytest.raises(MissingSettingError) as e:
        s.require("FRED_API_KEY")
    msg = str(e.value)
    assert "FRED_API_KEY" in msg
    assert ".env.example line" in msg and "secrets/.env" in msg


def test_inline_comment_value_counts_as_unset(clean_env):
    # python-dotenv reads `KEY=   # note` as "# note"
    s = clean_env(_env_file=None, LOCAL_LLM_MODEL="# the sensor model", SEC_CONTACT_EMAIL="   ")
    assert s.LOCAL_LLM_MODEL is None and s.SEC_CONTACT_EMAIL is None


def test_devils_advocate_must_differ_from_sensor_model(clean_env):
    with pytest.raises(ValidationError, match="DEVILS_ADVOCATE_MODEL must differ"):
        clean_env(_env_file=None, LOCAL_LLM_MODEL="qwen2.5:7b", DEVILS_ADVOCATE_MODEL="Qwen2.5:7B ")


def test_round_cap_never_above_five(clean_env):
    with pytest.raises(ValidationError):
        clean_env(_env_file=None, ROUND_CAP=6)


def test_status_never_prints_secrets(clean_env):
    s = clean_env(_env_file=None, FRED_API_KEY="abc123-not-a-real-key")
    assert "abc123" not in str(s.status())
    assert s.require("FRED_API_KEY") == "abc123-not-a-real-key"


SECRET_KEYS = ("FRED_API_KEY", "EIA_API_KEY", "SEC_CONTACT_EMAIL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
               "GOOGLE_API_KEY", "NVIDIA_API_KEY")


def test_env_example_template_holds_no_secrets():
    """.env.example is the file that gets committed; real values belong in secrets/.env (git-ignored)."""
    vals = dotenv_values(paths.ENV_EXAMPLE)
    filled = [k for k in SECRET_KEYS if (vals.get(k) or "").strip() and not vals[k].strip().startswith("#")]
    assert not filled, f".env.example holds values for {filled} - move them to secrets/.env and blank the template"


PLACEHOLDERS = {"", "your-key-here"}


def test_env_example_template_is_fully_blank():
    """Every value in the template is blank (or the placeholder 'your-key-here'), personal details included."""
    vals = dotenv_values(paths.ENV_EXAMPLE)
    filled = [k for k, v in vals.items() if (v or "").strip() not in PLACEHOLDERS and not (v or "").strip().startswith("#")]
    assert not filled, f".env.example holds values for {filled} - blank them (real values go in secrets/.env)"


def test_no_code_writes_secrets_env():
    """Static guard: nothing in src/ or tests/ opens secrets/.env (or secrets/) for writing."""
    import re

    target = re.compile(r"ENV_FILE|SECRETS_DIR|secrets[/\\]+\.env|[\"']secrets[\"']")
    write = re.compile(r"write_text|write_bytes|open\([^)]*[\"'][wax]b?\+?[\"']|set_key|unset_key|os\.replace|"
                       r"os\.rename|shutil\.(copy|move)|\.unlink\(|touch\(")
    hits = []
    for f in list((paths.ROOT / "src").rglob("*.py")) + list((paths.ROOT / "tests").rglob("*.py")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if target.search(line) and write.search(line) and "noqa: secrets-read-only" not in line:
                hits.append(f"{f.relative_to(paths.ROOT)}:{n}")
    assert not hits, f"code that may write secrets/: {hits}"


def _gitignore():
    pathspec = pytest.importorskip("pathspec")
    lines = (paths.ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    return pathspec.GitIgnoreSpec.from_lines(lines)


@pytest.mark.parametrize("path", [
    ".env", "secrets/.env", "secrets/anything.json", "deploy.key", "secrets/sec.key", "config/old.key",
    "data/raw/cbuae_enforcement.csv", "data/raw/sec/page_0000.html", "data/processed/events.parquet",
    "mlruns/mlflow.db", "src/scenariosense/__pycache__/x.pyc", ".claude/settings.local.json",
])
def test_gitignore_ignores(path):
    assert _gitignore().match_file(path), f"{path} would be committed"


@pytest.mark.parametrize("path", [
    ".env.example", "secrets/README.md", "data/synthetic/README.md", "data/external/pcold/PROVENANCE.md",
    "config/llm_models.yaml", "prereg/preregistration.yaml", "README.md",
])
def test_gitignore_keeps(path):
    assert not _gitignore().match_file(path), f"{path} would be ignored"


def test_blank_template_loads_with_defaults(clean_env):
    """Copying the all-blank .env.example must give a working Settings object (blank = default)."""
    s = clean_env(_env_file=str(paths.ENV_EXAMPLE))
    assert s.RANDOM_SEED == 42 and s.ROUND_CAP == 5 and s.VECTOR_STORE == "chroma"
    assert s.LLM_TRAINING_CUTOFF_MAX.isoformat() == "2025-07-23"
    assert s.FRED_API_KEY is None and s.SEC_CONTACT_EMAIL is None
