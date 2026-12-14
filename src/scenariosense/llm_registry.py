"""Training-cutoff guard for every LLM that sees held-out events.

The UAE can only validate (CLAUDE.md §8, H5) if >= 30 held-out events post-date the training data of EVERY model
that reads them: sensors, Verifier, Arbiter, Devil's Advocate and the single-LLM baseline. 2025-07-23 is the latest
cutoff that keeps 30 (data card §7), so it is a hard ceiling: LLM_TRAINING_CUTOFF_MAX.

Each model's cutoff comes from config/llm_models.yaml, which records the vendor's own wording and URL. A model that
is missing from the registry, has no documented cutoff ("unknown"), has a cutoff after the ceiling, or whose endpoint
now serves a different model is refused before anything runs:

    from scenariosense.llm_registry import require_llm_cutoffs
    require_llm_cutoffs()        # call at the start of every entry point that talks to an LLM
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from . import paths
from .config import Settings, get_settings

REGISTRY = paths.ROOT / "config" / "llm_models.yaml"
LLM_ROLES = ("LOCAL_LLM_MODEL", "DEVILS_ADVOCATE_MODEL")
ROLE_NAMES = {"LOCAL_LLM_MODEL": "sensors / Verifier / Arbiter", "DEVILS_ADVOCATE_MODEL": "Devil's Advocate"}


class ModelCutoffError(RuntimeError):
    """A configured LLM may have seen held-out events. The run must not start."""


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    provider: str
    vendor: str
    claimed_training_cutoff: str
    cutoff_wording: str | None = None
    source_url: str
    checked_on: dt.date
    release_date: str | None = None
    status: Literal["available", "deprecated", "rerouted", "restricted", "shut_down"]
    served_by: str | None = None
    shutdown_date: dt.date | None = None
    download_size: str | None = None
    size_source_url: str | None = None
    notes: str | None = None

    @field_validator("claimed_training_cutoff")
    @classmethod
    def _format(cls, v: str) -> str:
        if not re.fullmatch(r"unknown|\d{4}-\d{2}(-\d{2})?", v):
            raise ValueError("claimed_training_cutoff must be 'unknown', 'YYYY-MM' or 'YYYY-MM-DD'")
        return v

    @field_validator("source_url")
    @classmethod
    def _url(cls, v: str) -> str:
        if not v.startswith("https://"):
            raise ValueError("source_url must be the https URL the cutoff was read from")
        return v

    @property
    def cutoff_date(self) -> dt.date | None:
        """Month precision -> last day of the month (the model may hold data up to it). None if unknown."""
        c = self.claimed_training_cutoff
        if c == "unknown":
            return None
        y, m, *d = (int(x) for x in c.split("-"))
        return dt.date(y, m, d[0] if d else calendar.monthrange(y, m)[1])

    def problem(self, max_cutoff: dt.date, today: dt.date) -> str | None:
        """None if the model may see held-out events; otherwise the reason it may not."""
        if self.status == "rerouted":
            return (f"its endpoint now serves {self.served_by or 'another model'}, whose cutoff was not checked")
        if self.status == "restricted":
            return f"not callable with this project's API key ({self.notes or 'see registry'})"
        if self.status == "shut_down" or (self.shutdown_date and self.shutdown_date <= today):
            return f"shut down ({self.shutdown_date or 'date not recorded'})"
        if self.cutoff_date is None:
            return f"no documented training cutoff ({self.source_url}); 'unknown' is not allowed"
        if self.cutoff_date > max_cutoff:
            return (f"training cutoff {self.claimed_training_cutoff} (read as {self.cutoff_date}) is after "
                    f"LLM_TRAINING_CUTOFF_MAX {max_cutoff}")
        return None


def load_registry(path: Path = REGISTRY) -> dict[str, ModelEntry]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = [ModelEntry.model_validate(m) for m in raw.get("models", [])]
    ids = [e.id for e in entries]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate model ids in {path.name}: {sorted(dupes)}")
    return {e.id: e for e in entries}


def check_model(model_id: str, max_cutoff: dt.date, registry: dict[str, ModelEntry] | None = None,
                today: dt.date | None = None) -> ModelEntry:
    registry = load_registry() if registry is None else registry
    e = registry.get(model_id)
    if e is None:
        raise ModelCutoffError(f"{model_id!r} is not in config/llm_models.yaml - add it with its documented training "
                               "cutoff and source URL (or 'unknown', which is refused)")
    why = e.problem(max_cutoff, today or dt.date.today())
    if why:
        raise ModelCutoffError(f"{model_id!r}: {why}")
    return e


def prereg_cutoff() -> dt.date | None:
    """The evaluation cutoff recorded in prereg/preregistration.yaml (None if the file or the value is absent)."""
    from .eval.prereg import PREREG_YAML, load

    if not PREREG_YAML.exists():
        return None
    v = (load().get("global", {}).get("llm_training_cutoff") or {}).get("value")
    return None if v in (None, "") else (v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v)))


def require_llm_cutoffs(settings: Settings | None = None, roles: tuple[str, ...] = LLM_ROLES,
                        registry: dict[str, ModelEntry] | None = None, today: dt.date | None = None,
                        preregistered: dt.date | None | str = "from_file") -> dict[str, ModelEntry]:
    """Startup gate. Raises ModelCutoffError listing EVERY problem, or returns {role: entry}.

    `preregistered` is the evaluation cutoff in prereg/preregistration.yaml (read from the file by default)."""
    s = settings or get_settings()
    registry = load_registry() if registry is None else registry
    today = today or dt.date.today()
    ok: dict[str, ModelEntry] = {}
    problems: list[str] = []
    for role in roles:
        model_id = getattr(s, role, None)
        if not model_id:
            problems.append(f"{role} ({ROLE_NAMES.get(role, role)}) is not set in secrets/.env")
            continue
        try:
            ok[role] = check_model(model_id, s.LLM_TRAINING_CUTOFF_MAX, registry, today)
        except ModelCutoffError as e:
            problems.append(f"{role} ({ROLE_NAMES.get(role, role)}) = {e}")
    sensor, da = ok.get("LOCAL_LLM_MODEL"), ok.get("DEVILS_ADVOCATE_MODEL")
    if sensor and da and sensor.vendor.lower() == da.vendor.lower():
        problems.append(f"DEVILS_ADVOCATE_MODEL and LOCAL_LLM_MODEL are both from {da.vendor}; the Devil's Advocate "
                        "must come from a different vendor (CLAUDE.md §2.4, §5)")
    if ok and s.LLM_TRAINING_CUTOFF:
        latest = max(e.cutoff_date for e in ok.values())
        if s.LLM_TRAINING_CUTOFF < latest:
            problems.append(f"LLM_TRAINING_CUTOFF {s.LLM_TRAINING_CUTOFF} is earlier than the latest configured model "
                            f"cutoff {latest}; held-out events must post-date every model's training data")
    pre = prereg_cutoff() if preregistered == "from_file" else preregistered
    if pre and ok and pre < max(e.cutoff_date for e in ok.values()):
        problems.append(f"pre-registered llm_training_cutoff {pre} is earlier than the latest configured model cutoff "
                        f"{max(e.cutoff_date for e in ok.values())}; amend prereg/preregistration.yaml first")
    if pre and s.LLM_TRAINING_CUTOFF and s.LLM_TRAINING_CUTOFF != pre:
        problems.append(f"LLM_TRAINING_CUTOFF {s.LLM_TRAINING_CUTOFF} in secrets/.env differs from the pre-registered "
                        f"llm_training_cutoff {pre}; set LLM_TRAINING_CUTOFF={pre}")
    if s.LLM_TRAINING_CUTOFF and s.LLM_TRAINING_CUTOFF > s.LLM_TRAINING_CUTOFF_MAX:
        problems.append(f"LLM_TRAINING_CUTOFF {s.LLM_TRAINING_CUTOFF} is after LLM_TRAINING_CUTOFF_MAX "
                        f"{s.LLM_TRAINING_CUTOFF_MAX}")
    if problems:
        raise ModelCutoffError("Refusing to start - LLM training-cutoff check failed:\n  - " + "\n  - ".join(problems)
                               + f"\nMaximum allowed cutoff: {s.LLM_TRAINING_CUTOFF_MAX}. "
                                 "Allowed models are listed by `python -m scenariosense check-models`.")
    return ok


def latest_configured_cutoff(settings: Settings | None = None) -> dt.date | None:
    """Latest training cutoff among the configured models (the effective cutoff for held-out events)."""
    try:
        return max(e.cutoff_date for e in require_llm_cutoffs(settings).values())
    except (ModelCutoffError, ValueError):
        return None


def registry_report(max_cutoff: dt.date, today: dt.date | None = None) -> list[dict]:
    today = today or dt.date.today()
    rows = []
    for e in load_registry().values():
        why = e.problem(max_cutoff, today)
        rows.append({"model": e.id, "provider": e.provider, "vendor": e.vendor,
                     "cutoff": e.claimed_training_cutoff, "status": e.status,
                     "size": e.download_size or "", "allowed": "yes" if why is None else "NO",
                     "reason": why or ""})
    return rows
