"""LLM client: one interface for every model call, so each call is checked, deterministic and recorded.

    client = OllamaClient.for_role("LOCAL_LLM_MODEL")      # refuses a model the cutoff registry does not allow
    reply = client.chat(messages, schema=..., call_tag="h1_zero_shot")

Rules enforced here:
  * the model must pass config/llm_models.yaml (documented cutoff <= LLM_TRAINING_CUTOFF_MAX, callable) AND its
    cutoff must not be after the pre-registered llm_training_cutoff - otherwise held-out events may be memorised;
  * temperature 0 and a fixed seed by default (reproducibility, CLAUDE.md §2.10);
  * every call returns an LLMCall record (model, digest, options, prompt hashes, raw text, latency) for the log.

ScriptedLLM is a no-network stand-in for tests: it answers from a function and records calls the same way.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .repro import sha256_text

DEFAULT_OPTIONS = {"temperature": 0.0, "seed": 42, "num_ctx": 8192}


class LLMError(RuntimeError):
    """The model could not be reached or returned nothing usable."""


@dataclass
class LLMCall:
    call_tag: str
    model: str
    model_digest: str | None
    provider: str
    options: dict
    messages_sha256: str
    schema_sha256: str | None
    text: str
    started_at: str
    latency_s: float
    error: str | None = None
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def _messages_sha(messages: list[dict]) -> str:
    return sha256_text(json.dumps(messages, ensure_ascii=False, sort_keys=True))


def write_calls_jsonl(path: Path, calls: list[LLMCall]) -> Path:
    """Append call records (the evidence trail for every LLM output used in an evaluation)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for c in calls:
            f.write(c.to_json() + "\n")
    return path


class LLMClient:
    provider = "abstract"
    model = "abstract"

    def _complete(self, messages: list[dict], schema: dict | None, options: dict) -> tuple[str, dict]:
        raise NotImplementedError

    def model_digest(self) -> str | None:
        return None

    def chat(self, messages: list[dict], *, schema: dict | None = None, options: dict | None = None,
             call_tag: str = "") -> LLMCall:
        opts = {**DEFAULT_OPTIONS, **(options or {})}
        started, t0 = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), time.perf_counter()
        text, meta, err = "", {}, None
        try:
            text, meta = self._complete(messages, schema, opts)
        except LLMError as e:
            err = str(e)
        return LLMCall(call_tag=call_tag, model=self.model, model_digest=self.model_digest(), provider=self.provider,
                       options=opts, messages_sha256=_messages_sha(messages),
                       schema_sha256=sha256_text(json.dumps(schema, sort_keys=True)) if schema else None,
                       text=text, started_at=started, latency_s=round(time.perf_counter() - t0, 3), error=err,
                       meta=meta)


class OllamaClient(LLMClient):
    """Local open-weight model through Ollama's /api/chat (stream off, JSON-schema constrained output)."""
    provider = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout_s: float = 600.0,
                 check: bool = True):
        if check:
            require_allowed(model)
        self.model, self.base_url, self.timeout_s = model, base_url.rstrip("/"), timeout_s
        self._digest: str | None = None

    @classmethod
    def for_role(cls, role: str = "LOCAL_LLM_MODEL") -> "OllamaClient":
        from .config import get_settings

        s = get_settings()
        model = getattr(s, role, None)
        if not model:
            raise LLMError(f"{role} is not set - add `{role}=<ollama tag>` to secrets/.env (see .env.example)")
        return cls(model, s.LOCAL_LLM_BASE_URL or "http://localhost:11434")

    def _post(self, path: str, body: dict) -> dict:
        import httpx

        try:
            r = httpx.post(self.base_url + path, json=body, timeout=self.timeout_s)
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama not reachable at {self.base_url} ({type(e).__name__}); is `ollama serve` running?")
        if r.status_code != 200:
            raise LLMError(f"Ollama {path} returned HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def model_digest(self) -> str | None:
        if self._digest is None:
            try:
                tags = self._post_get("/api/tags").get("models", [])
                self._digest = next((m.get("digest") for m in tags if m.get("name") == self.model
                                     or m.get("model") == self.model), None)
            except LLMError:
                self._digest = None
        return self._digest

    def _post_get(self, path: str) -> dict:
        import httpx

        try:
            r = httpx.get(self.base_url + path, timeout=30)
            return r.json() if r.status_code == 200 else {}
        except httpx.HTTPError as e:
            raise LLMError(str(e))

    def _complete(self, messages, schema, options):
        body = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if schema:
            body["format"] = schema
        out = self._post("/api/chat", body)
        text = (out.get("message") or {}).get("content", "")
        if not text:
            raise LLMError("empty reply")
        meta = {k: out.get(k) for k in ("prompt_eval_count", "eval_count", "total_duration", "done_reason")}
        return text, meta


class ScriptedLLM(LLMClient):
    """Test double: `answer(messages, schema) -> str`. Never touches the network; model id is 'scripted'."""
    provider = "scripted"

    def __init__(self, answer: Callable[[list[dict], dict | None], str], model: str = "scripted"):
        self.answer, self.model = answer, model
        self.seen: list[list[dict]] = []

    def _complete(self, messages, schema, options):
        self.seen.append(messages)
        text = self.answer(messages, schema)
        if text is None:
            raise LLMError("scripted failure")
        return text, {}


def require_allowed(model: str) -> None:
    """Registry gate plus the pre-registered cutoff: a model newer than the protocol's cutoff is refused."""
    from .config import get_settings
    from .llm_registry import ModelCutoffError, check_model, prereg_cutoff

    e = check_model(model, get_settings().LLM_TRAINING_CUTOFF_MAX)
    pre = prereg_cutoff()
    if pre and e.cutoff_date > pre:
        raise ModelCutoffError(f"{model!r}: training cutoff {e.cutoff_date} is after the pre-registered "
                               f"llm_training_cutoff {pre}; amend the pre-registration first")


def parse_json(text: str) -> dict | None:
    """Strict JSON object, or the first {...} block in the text. None if neither parses."""
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""):
        try:
            v = json.loads(candidate)
            if isinstance(v, dict):
                return v
        except (json.JSONDecodeError, ValueError):
            continue
    return None
