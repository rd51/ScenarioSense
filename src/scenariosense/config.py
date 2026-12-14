"""Typed settings loaded from secrets/.env (never from a committed file).

Usage:
    from scenariosense.config import get_settings
    s = get_settings()
    key = s.require("FRED_API_KEY")      # raises MissingSettingError with the exact .env line to set

Rules (CLAUDE.md §2, secrets/README.md):
  * keys live only in secrets/.env (git-ignored); nothing is hard-coded;
  * secrets/.env is only ever READ - no code, test or script writes it (tests enforce this);
  * a missing key fails loudly, naming the key and the .env.example line to copy;
  * the Devil's Advocate model must differ from the sensor model (provider heterogeneity);
  * the debate round cap is at most 5 (CLAUDE.md §5).
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from . import paths

# Human hints shown when a key is missing (where to get it).
_KEY_HINTS: dict[str, str] = {
    "FRED_API_KEY": "free key: https://fred.stlouisfed.org/docs/api/api_key.html",
    "EIA_API_KEY": "free key: https://www.eia.gov/opendata/register.php",
    "SEC_CONTACT_EMAIL": "a real contact email; SEC EDGAR fair-access policy requires it in the User-Agent",
    "SEC_CONTACT_NAME": "your name; sent with SEC_CONTACT_EMAIL in the SEC User-Agent only",
    "LOCAL_LLM_MODEL": "the local open-weight model used by the sensor agents (e.g. an Ollama model tag)",
    "DEVILS_ADVOCATE_MODEL": "a DIFFERENT model from LOCAL_LLM_MODEL (provider heterogeneity)",
    "LLM_TRAINING_CUTOFF": "YYYY-MM-DD training cutoff of the latest-cutoff LLM in the pipeline",
}


class MissingSettingError(RuntimeError):
    """Raised when a required setting is blank. The message names the key and the .env line."""


def _example_line(key: str) -> int | None:
    try:
        for i, line in enumerate(paths.ENV_EXAMPLE.read_text(encoding="utf-8").splitlines(), start=1):
            if line.split("=", 1)[0].strip() == key:
                return i
    except OSError:
        return None
    return None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(paths.ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- data-source keys (free) ---
    FRED_API_KEY: SecretStr | None = None
    EIA_API_KEY: SecretStr | None = None
    SEC_CONTACT_EMAIL: str | None = None
    SEC_CONTACT_NAME: str | None = None

    # --- LLMs ---
    LOCAL_LLM_BASE_URL: str = "http://localhost:11434"
    LOCAL_LLM_MODEL: str | None = None
    DEVILS_ADVOCATE_MODEL: str | None = None
    LLM_TRAINING_CUTOFF: dt.date | None = None
    # Hard ceiling on the training cutoff of EVERY LLM that sees held-out events (sensors, Verifier, Arbiter,
    # Devil's Advocate, single-LLM baseline). 2025-07-23 is the latest cutoff that still leaves >= 30 UAE
    # held-out post-cutoff events (data card section 7). Enforced by scenariosense.llm_registry.
    LLM_TRAINING_CUTOFF_MAX: dt.date = dt.date(2025, 7, 23)
    OPENAI_API_KEY: SecretStr | None = None
    ANTHROPIC_API_KEY: SecretStr | None = None
    GOOGLE_API_KEY: SecretStr | None = None
    NVIDIA_API_KEY: SecretStr | None = None
    EMBEDDINGS_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- runtime ---
    JURISDICTION: str = "UAE"
    VECTOR_STORE: str = "chroma"
    DUCKDB_PATH: str = "./data/scenariosense.duckdb"
    MLFLOW_TRACKING_URI: str = "./mlruns"
    RANDOM_SEED: int = 42
    ROUND_CAP: int = Field(default=5, ge=1, le=5)
    LLM_PROVIDER_SENSORS: str = "local"

    # --- import locations for the hand-scraped files ---
    RAW_SOURCE_DIR: str = "../scrapped data"
    PCOLD_SOURCE_DIR: str = "../data/external/pcold"

    @model_validator(mode="before")
    @classmethod
    def _blank_or_comment_is_unset(cls, data: Any) -> Any:
        # A blank value (or python-dotenv's "# comment" from `KEY=   # comment`) means "not set": drop it so the
        # field's default applies. A freshly copied, all-blank .env.example therefore loads with the defaults.
        if isinstance(data, dict):
            return {k: (v.strip() if isinstance(v, str) else v) for k, v in data.items()
                    if not (isinstance(v, str) and (v.strip() == "" or v.strip().startswith("#")))}
        return data

    @field_validator("VECTOR_STORE")
    @classmethod
    def _vector_store(cls, v: str) -> str:
        if v not in {"chroma", "faiss"}:
            raise ValueError("VECTOR_STORE must be 'chroma' or 'faiss'")
        return v

    @model_validator(mode="after")
    def _heterogeneous_devils_advocate(self) -> "Settings":
        if self.LOCAL_LLM_MODEL and self.DEVILS_ADVOCATE_MODEL and (
            self.LOCAL_LLM_MODEL.strip().lower() == self.DEVILS_ADVOCATE_MODEL.strip().lower()
        ):
            raise ValueError(
                "DEVILS_ADVOCATE_MODEL must differ from LOCAL_LLM_MODEL (CLAUDE.md §2.4: mixing "
                "providers suppresses conformity). Set a different model in secrets/.env."
            )
        return self

    # ---------------------------------------------------------------- helpers
    def require(self, key: str) -> str:
        """Return a required setting as plain text or raise a clear, actionable error."""
        val = getattr(self, key, None)
        if isinstance(val, SecretStr):
            val = val.get_secret_value()
        if val is None or (isinstance(val, str) and not val.strip()):
            line = _example_line(key)
            where = f".env.example line {line}: `{key}=`" if line else f"`{key}=`"
            hint = _KEY_HINTS.get(key, "")
            env_state = "exists" if paths.ENV_FILE.exists() else "does NOT exist yet (copy .env.example to it)"
            raise MissingSettingError(
                f"{key} is not set. Add it to secrets/.env ({where}); secrets/.env {env_state}."
                + (f" Hint: {hint}." if hint else "")
            )
        return val if isinstance(val, str) else str(val)

    def resolve(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (paths.ROOT / q).resolve()

    def status(self) -> dict[str, str]:
        """Which settings are set - never prints secret values."""
        out = {}
        for k in type(self).model_fields:
            v = getattr(self, k)
            if isinstance(v, SecretStr):
                out[k] = "set (hidden)" if v.get_secret_value() else "MISSING"
            elif v is None:
                out[k] = "MISSING"
            elif k in ("SEC_CONTACT_EMAIL", "SEC_CONTACT_NAME"):
                out[k] = "set (hidden)"
            else:
                out[k] = str(v)
        return out


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
