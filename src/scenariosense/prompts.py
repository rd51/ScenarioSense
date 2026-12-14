"""Versioned prompt registry.

Every agent prompt is a file under prompts/<agent>/<version>.md. Loading returns the text plus its
SHA-256, which the caller must log (MLflow tag `prompt.<agent>`) so any card can be traced to the
exact prompt that produced it.

File format: an optional front block of `<!-- ... -->` notes (kept in the hash, never sent), then `# SYSTEM` and
`# USER` sections. Placeholders are `{{name}}`; render() refuses a missing or an unused value, so a prompt cannot be
silently half-filled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import paths
from .repro import sha256_text


@dataclass(frozen=True)
class Prompt:
    agent: str
    version: str
    text: str
    sha256: str

    @property
    def placeholders(self) -> set[str]:
        return set(_SLOT.findall(self.text))

    def _section(self, name: str) -> str:
        m = re.search(rf"^# {name}\s*$(.*?)(?=^# (?:SYSTEM|USER)\s*$|\Z)", self.text, re.S | re.M)
        return m.group(1).strip() if m else ""

    def render(self, **values: str) -> list[dict]:
        """Chat messages with every {{slot}} filled. Raises on a missing or an unexpected value."""
        missing, extra = self.placeholders - set(values), set(values) - self.placeholders
        if missing or extra:
            raise ValueError(f"prompt {self.agent}/{self.version}: missing {sorted(missing)}, unexpected {sorted(extra)}")
        fill = lambda t: _SLOT.sub(lambda m: str(values[m.group(1)]), t)  # noqa: E731
        system, user = self._section("SYSTEM"), self._section("USER")
        if not user:
            raise ValueError(f"prompt {self.agent}/{self.version} has no '# USER' section")
        return ([{"role": "system", "content": fill(system)}] if system else []) + [{"role": "user", "content": fill(user)}]


_SLOT = re.compile(r"\{\{(\w+)\}\}")


def load_prompt(agent: str, version: str) -> Prompt:
    f = paths.PROMPTS_DIR / agent / f"{version}.md"
    if not f.exists():
        raise FileNotFoundError(f"No prompt {agent}/{version}.md under {paths.PROMPTS_DIR}")
    text = f.read_text(encoding="utf-8")
    return Prompt(agent=agent, version=version, text=text, sha256=sha256_text(text))


def registry() -> dict[str, dict[str, str]]:
    """{agent: {version: sha256}} for every prompt file on disk."""
    out: dict[str, dict[str, str]] = {}
    if not paths.PROMPTS_DIR.exists():
        return out
    for f in sorted(paths.PROMPTS_DIR.glob("*/*.md")):
        out.setdefault(f.parent.name, {})[f.stem] = sha256_text(f.read_text(encoding="utf-8"))
    return out
