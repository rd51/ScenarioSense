"""S5 audit/trace log: append-only, hash-chained JSONL beside every layer (config/observability.yaml).

Each record is
    {seq, ts, layer, kind, actor, subject, run_id, payload, refs, prev, hash}
where `hash = sha256(canonical JSON of the record without "hash")` and `prev` is the previous record's hash (the
first record's prev is the genesis value). `refs` lists hashes of earlier records this one depends on (a card refers
to its retrieval, LLM call and gate records), so `lineage()` walks a card back to its sources.

Guarantee (stated, not overstated): tamper-EVIDENT. An edited, deleted, inserted or reordered record breaks the chain
and `verify()` names the first bad record; anchors (the head written to a side file every N records, and optionally to
MLflow) make truncation from the end detectable too. It is not tamper-proof: a local file can always be rewritten
wholesale - that is what the off-file anchor is for.

Secrets never reach the log: keys that look like credentials are redacted, and the VALUES of the secret settings
(API keys, the SEC contact name/email) are replaced wherever they occur in a payload, before hashing or writing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from .. import paths

CONFIG = paths.CONFIG_DIR / "observability.yaml"
FIELDS = ("seq", "ts", "layer", "kind", "actor", "subject", "run_id", "payload", "refs", "prev")


class AuditError(RuntimeError):
    pass


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def record_hash(rec: dict) -> str:
    return hashlib.sha256(canonical({k: rec[k] for k in FIELDS}).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- redaction


def _secret_values(fields: Iterable[str]) -> dict[str, str]:
    """{FIELD: value} for the secret settings that are set. Held in memory only; never returned to a caller."""
    try:
        from ..config import get_settings

        s = get_settings()
    except Exception:  # noqa: BLE001 - no .env (tests, CI): nothing to redact by value
        return {}
    out = {}
    for f in fields:
        v = getattr(s, f, None)
        v = v.get_secret_value() if hasattr(v, "get_secret_value") else v
        if isinstance(v, str) and len(v.strip()) >= 4:
            out[f] = v.strip()
    return out


class Redactor:
    def __init__(self, cfg: dict | None = None, secret_values: dict[str, str] | None = None):
        r = (cfg or load_config())["redaction"]
        self.key_re = re.compile(r["key_pattern"])
        self._values = secret_values if secret_values is not None else _secret_values(r["settings_fields"])
        self.count = 0

    def __call__(self, obj, key: str | None = None):
        if key is not None and self.key_re.search(str(key)) and obj not in (None, "", [], {}):
            self.count += 1
            return f"[REDACTED:{key}]"
        if isinstance(obj, dict):
            return {str(k): self(v, str(k)) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self(v) for v in obj]
        if isinstance(obj, str):
            for name, val in self._values.items():
                if val in obj:
                    self.count += 1
                    obj = obj.replace(val, f"[REDACTED:{name}]")
        return obj


# ----------------------------------------------------------------------------- the log


@dataclass(frozen=True)
class Verification:
    ok: bool
    n_records: int
    head: str | None
    first_bad_seq: int | None = None
    problem: str | None = None
    anchors_checked: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class AuditLog:
    def __init__(self, name: str | None = None, directory: Path | None = None, cfg: dict | None = None,
                 redactor: Redactor | None = None):
        self.cfg = cfg or load_config()
        a = self.cfg["audit"]
        self.name = name or a["default_log"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.name):
            raise AuditError(f"bad log name {self.name!r}")
        self.dir = Path(directory) if directory else paths.ROOT / a["dir"]
        self.path = self.dir / f"{self.name}.jsonl"
        self.anchor_path = self.dir / f"{self.name}.anchors.jsonl"
        self.lock_path = self.dir / f"{self.name}.lock"
        self.redact = redactor or Redactor(self.cfg)

    # --- writing
    def _lock(self) -> None:
        a = self.cfg["audit"]
        t0 = time.time()
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return
            except FileExistsError:
                try:
                    if time.time() - self.lock_path.stat().st_mtime > a["stale_lock_s"]:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() - t0 > a["lock_timeout_s"]:
                    raise AuditError(f"audit log {self.name} is locked ({self.lock_path})") from None
                time.sleep(0.05)

    def _unlock(self) -> None:
        self.lock_path.unlink(missing_ok=True)

    def _tail(self) -> dict | None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return None
        with self.path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            pos, buf = f.tell(), b""
            while pos > 0:
                step = min(65536, pos)
                pos -= step
                f.seek(pos)
                buf = f.read(step) + buf
                lines = buf.rstrip(b"\n").split(b"\n")
                if len(lines) > 1 or pos == 0:
                    return json.loads(lines[-1])
        return None

    def append(self, kind: str, payload: dict, *, layer: str, actor: str, subject: str | None = None,
               run_id: str | None = None, refs: Iterable[str] = ()) -> dict:
        """Append one record and return it (with its hash). Payload secrets are redacted first."""
        if layer not in self.cfg["layers"]:
            raise AuditError(f"unknown layer {layer!r}; expected one of {self.cfg['layers']}")
        if not isinstance(payload, dict):
            raise AuditError("payload must be a dict")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock()
        try:
            last = self._tail()
            rec = {"seq": (last["seq"] + 1) if last else 0,
                   "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds"),
                   "layer": layer, "kind": str(kind), "actor": str(actor), "subject": subject, "run_id": run_id,
                   "payload": json.loads(canonical(self.redact(payload))), "refs": list(refs),
                   "prev": last["hash"] if last else self.cfg["audit"]["genesis_prev"]}
            rec["hash"] = record_hash(rec)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(canonical(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
            every = int(self.cfg["audit"]["anchor_every"] or 0)
            if every and (rec["seq"] + 1) % every == 0:
                self._write_anchor(rec)
        finally:
            self._unlock()
        return rec

    def _write_anchor(self, rec: dict, note: str = "") -> dict:
        a = {"n_records": rec["seq"] + 1, "head": rec["hash"], "ts": rec["ts"], "note": note}
        with self.anchor_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(canonical(a) + "\n")
        return a

    def anchor(self, note: str = "", mlflow_run=None) -> dict | None:
        """Record the current head in the side file (and as MLflow tags when a run is given)."""
        self._lock()
        try:
            last = self._tail()
            if last is None:
                return None
            a = self._write_anchor(last, note)
        finally:
            self._unlock()
        if mlflow_run is not None:
            import mlflow

            mlflow.set_tags({f"audit.{self.name}.head": a["head"], f"audit.{self.name}.n": str(a["n_records"])})
        return a

    # --- reading
    def records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def verify(self) -> Verification:
        prev, n, head = self.cfg["audit"]["genesis_prev"], 0, None
        hashes: list[str] = []
        seen: set[str] = set()
        try:
            with self.path.open(encoding="utf-8") if self.path.exists() else open(os.devnull) as f:
                for i, line in enumerate(f):
                    if not line.strip():
                        return Verification(False, n, head, i, "blank line inside the log")
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        return Verification(False, n, head, i, "unparseable record")
                    if set(rec) != set(FIELDS) | {"hash"}:
                        return Verification(False, n, head, i, f"unexpected fields {sorted(set(rec) ^ (set(FIELDS) | {'hash'}))}")
                    if rec["seq"] != i:
                        return Verification(False, n, head, i, f"sequence gap: expected {i}, found {rec['seq']}")
                    if rec["prev"] != prev:
                        return Verification(False, n, head, i, "chain broken: prev does not match the previous hash")
                    if record_hash(rec) != rec["hash"]:
                        return Verification(False, n, head, i, "record content does not match its hash (edited)")
                    if any(r not in seen for r in rec["refs"]):
                        return Verification(False, n, head, i, "refers to a record that is not earlier in the log")
                    prev = head = rec["hash"]
                    hashes.append(head)
                    seen.add(head)
                    n += 1
        except OSError as e:
            return Verification(False, n, head, None, f"cannot read log: {e}")
        checked = 0
        if self.anchor_path.exists():
            for line in self.anchor_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                a = json.loads(line)
                k = int(a["n_records"])
                if k > n:
                    return Verification(False, n, head, n, f"truncated: an anchor records {k} records, log has {n}",
                                        checked)
                if hashes[k - 1] != a["head"]:
                    return Verification(False, n, head, k - 1, "anchor head does not match the log", checked)
                checked += 1
        return Verification(True, n, head, anchors_checked=checked)

    def trace(self, subject: str) -> list[dict]:
        return [r for r in self.records() if r["subject"] == subject]

    def lineage(self, record_hash_: str) -> list[dict]:
        """The record and every record it refers to, transitively, oldest first."""
        by_hash = {r["hash"]: r for r in self.records()}
        if record_hash_ not in by_hash:
            raise AuditError(f"no record {record_hash_[:12]}… in {self.path}")
        seen, todo = {}, [record_hash_]
        while todo:
            h = todo.pop()
            if h in seen or h not in by_hash:
                continue
            seen[h] = by_hash[h]
            todo += by_hash[h]["refs"]
        return sorted(seen.values(), key=lambda r: r["seq"])
