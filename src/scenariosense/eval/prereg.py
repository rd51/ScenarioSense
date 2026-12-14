"""Pre-registration lock: freeze metrics/thresholds BEFORE any test run (CLAUDE.md §9).

    python -m scenariosense prereg lock      # hash prereg/preregistration.yaml -> prereg/LOCK.json
    python -m scenariosense prereg verify    # recompute and compare
    python -m scenariosense prereg render    # -> prereg/PREREGISTRATION.md (human-readable)
    python -m scenariosense prereg amend --note "why"   # only while no evaluation run exists
    python -m scenariosense prereg rehash --note "why"  # same content, line-ending-independent hash (one-off)

The hash is of the file with line endings normalised to LF (repro.sha256_text_file), so the lock verifies on every
teammate's machine whatever git's core.autocrlf does. Lock entries made before 15 Dec 2026 hashed raw bytes; an entry
says which method it used (`hash_method`; absent = raw bytes).

Evaluation code (Phase 2+) must start with `require_locked()` and log the returned hash.
"""

from __future__ import annotations

import datetime as dt
import json

import yaml

from .. import paths
from ..repro import TEXT_HASH_METHOD, mlflow_tracking_uri, sha256_file, sha256_text_file

PREREG_YAML = paths.PREREG_DIR / "preregistration.yaml"
LOCK = paths.PREREG_DIR / "LOCK.json"
AMENDMENTS = paths.PREREG_DIR / "AMENDMENTS.md"
RENDERED = paths.PREREG_DIR / "PREREGISTRATION.md"
EVAL_STAGE_TAG = ("ss.stage", "evaluation")


class PreregError(RuntimeError):
    pass


STATUSES = ("pending_team_signoff", "approved")


def _status(data: dict) -> str:
    st = data.get("status")
    if st not in STATUSES:
        raise PreregError(f"preregistration.yaml needs a top-level 'status' in {STATUSES}, found {st!r}")
    return st


def load() -> dict:
    return yaml.safe_load(PREREG_YAML.read_text(encoding="utf-8"))


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def evaluation_runs_exist() -> bool:
    """True once any MLflow run is tagged ss.stage=evaluation (after that the protocol is frozen)."""
    try:
        import mlflow

        mlflow.set_tracking_uri(mlflow_tracking_uri())
        runs = mlflow.search_runs(search_all_experiments=True,
                                  filter_string=f"tags.`{EVAL_STAGE_TAG[0]}` = '{EVAL_STAGE_TAG[1]}'",
                                  max_results=1)
        return len(runs) > 0
    except Exception as e:  # cannot prove there are none -> refuse to amend
        raise PreregError(f"cannot check MLflow for evaluation runs ({e}); refusing to amend") from e


def _hash_for(entry: dict | None) -> str:
    """The file's hash by the method the lock entry used (raw bytes for entries made before `hash_method`)."""
    if entry is not None and entry.get("hash_method") != TEXT_HASH_METHOD:
        return sha256_file(PREREG_YAML)
    return sha256_text_file(PREREG_YAML)


def lock(note: str = "") -> dict:
    if LOCK.exists():
        cur = json.loads(LOCK.read_text(encoding="utf-8"))
        if cur["sha256"] == _hash_for(cur):
            return {**cur, "message": "already locked; file unchanged"}
        raise PreregError("LOCK.json exists and the protocol changed - use `prereg amend --note ...` instead")
    data = load()
    entry = {"version": data["protocol"]["version"], "sha256": sha256_text_file(PREREG_YAML), "hash_method": TEXT_HASH_METHOD,
             "locked_at": _now(), "file": "prereg/preregistration.yaml", "note": note or "initial lock (Phase 1)",
             "evaluation_runs_at_lock": False}
    LOCK.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    render_markdown()
    return entry


def verify() -> dict:
    if not LOCK.exists():
        raise PreregError("pre-registration is NOT locked - run `python -m scenariosense prereg lock`")
    cur = json.loads(LOCK.read_text(encoding="utf-8"))
    actual = _hash_for(cur)
    ok = actual == cur["sha256"]
    return {"locked": True, "matches": ok, "version": cur["version"], "status": _status(load()),
            "sha256_locked": cur["sha256"], "sha256_actual": actual,
            "hash_method": cur.get("hash_method", "sha256 of the raw bytes")}


def require_locked() -> str:
    """Call at the start of every evaluation. Returns the hash to log as MLflow tag `prereg_sha256`."""
    v = verify()
    if not v["matches"]:
        raise PreregError("preregistration.yaml differs from its lock - amend properly or revert the file")
    if v["status"] != "approved":
        raise PreregError(f"pre-registration status is '{v['status']}': the team must sign off (set status: approved "
                          "by amendment) before any evaluation or baseline test run")
    return v["sha256_locked"]


def amend(reason: str) -> dict:
    if not reason.strip():
        raise PreregError("an amendment needs a reason (--note)")
    if evaluation_runs_exist():
        raise PreregError("evaluation runs exist - the protocol is frozen; report deviations instead")
    prev = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else None
    data = load()
    _status(data)
    new_sha = sha256_text_file(PREREG_YAML)
    if prev and prev["sha256"] == _hash_for(prev):
        raise PreregError("file unchanged since the lock - edit preregistration.yaml (and bump protocol.version) first")
    if prev and data["protocol"]["version"] == prev["version"]:
        raise PreregError("bump protocol.version in preregistration.yaml before amending")
    entry = {"version": data["protocol"]["version"], "sha256": new_sha, "hash_method": TEXT_HASH_METHOD,
             "locked_at": _now(), "file": "prereg/preregistration.yaml", "note": reason, "previous": prev,
             "evaluation_runs_at_lock": False}
    LOCK.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    with open(AMENDMENTS, "a", encoding="utf-8") as f:
        f.write(f"\n## v{entry['version']} - {entry['locked_at']}\n\n- Reason: {reason}\n"
                f"- Previous: v{prev['version'] if prev else '-'} `{prev['sha256'][:12] if prev else '-'}`"
                f" -> `{new_sha[:12]}`\n- No evaluation runs existed at amendment time.\n")
    render_markdown()
    return entry


def _variants(path) -> set[str]:
    """Raw-byte hashes of the file as it is, with LF endings, and with CRLF endings: the same CONTENT on any machine."""
    import hashlib

    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {hashlib.sha256(x).hexdigest() for x in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def rehash(reason: str) -> dict:
    """Re-record the CURRENT lock under the line-ending-independent hash. Refused unless the file's content is
    exactly what the current entry locked (up to line endings). Version, status and content are unchanged; the
    previous entry is kept under `previous` and the change is logged in AMENDMENTS.md."""
    if not reason.strip():
        raise PreregError("a rehash needs a reason (--note)")
    if not LOCK.exists():
        raise PreregError("pre-registration is NOT locked - nothing to rehash")
    prev = json.loads(LOCK.read_text(encoding="utf-8"))
    if prev.get("hash_method") == TEXT_HASH_METHOD:
        if prev["sha256"] == sha256_text_file(PREREG_YAML):
            return {**prev, "message": "already line-ending-independent; nothing to do"}
        raise PreregError("preregistration.yaml differs from its lock - amend properly or revert the file")
    if prev["sha256"] not in _variants(PREREG_YAML):
        raise PreregError("preregistration.yaml content differs from the locked version - a rehash only re-records "
                          "unchanged content; use amend for a changed protocol")
    if evaluation_runs_exist():
        raise PreregError("evaluation runs exist - the protocol is frozen; report deviations instead")
    data = load()
    if str(data["protocol"]["version"]) != str(prev["version"]):
        raise PreregError("protocol.version differs from the locked entry - that is an amendment, not a rehash")
    new_sha = sha256_text_file(PREREG_YAML)
    entry = {"version": prev["version"], "sha256": new_sha, "hash_method": TEXT_HASH_METHOD, "locked_at": _now(),
             "file": "prereg/preregistration.yaml", "note": reason, "content_unchanged_from_previous": True,
             "previous": prev, "evaluation_runs_at_lock": False}
    LOCK.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    with open(AMENDMENTS, "a", encoding="utf-8") as f:
        f.write(f"\n## v{entry['version']} (hash method only) - {entry['locked_at']}\n\n- Reason: {reason}\n"
                f"- Content, version and status UNCHANGED (verified: the file matches the locked v{prev['version']} "
                f"`{prev['sha256'][:12]}` byte-for-byte up to line endings).\n"
                f"- Hash: raw bytes `{prev['sha256'][:12]}` -> {TEXT_HASH_METHOD} `{new_sha[:12]}`\n"
                "- No evaluation runs existed at the time.\n")
    render_markdown()
    return entry


def _fmt(v, indent: int = 0) -> str:
    pad = "  " * indent
    out: list[str] = []
    if isinstance(v, dict):
        for k, x in v.items():
            if isinstance(x, (dict, list)):
                out += [f"{pad}- **{k}**:", _fmt(x, indent + 1)]
            else:
                out.append(f"{pad}- **{k}**: {x}")
    elif isinstance(v, list):
        for x in v:
            out += ([f"{pad}-", _fmt(x, indent + 1)] if isinstance(x, (dict, list)) else [f"{pad}- {x}"])
    else:
        out.append(f"{pad}{v}")
    return "\n".join(out)


def render_markdown() -> str:
    data = load()
    lock_info = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else None
    lines = [f"# {data['protocol']['title']}", "",
             "> Generated from `prereg/preregistration.yaml` (the authoritative file). Do not edit by hand.", ""]
    if lock_info:
        lines += [f"**Locked** v{lock_info['version']} at {lock_info['locked_at']} - SHA-256 `{lock_info['sha256']}`", ""]
    else:
        lines += ["**NOT LOCKED**", ""]
    for section in ("protocol", "global"):
        lines += [f"## {section.title()}", "", _fmt(data[section]), ""]
    lines += ["## Hypotheses", ""]
    for hid, h in data["hypotheses"].items():
        lines += [f"### {hid} - {h['claim']}", "", _fmt({k: v for k, v in h.items() if k != 'claim'}), ""]
    for section in ("composite_distance_d", "convergence_protocol", "kind2_early_warning", "gates"):
        lines += [f"## {section.replace('_', ' ').title()}", "", _fmt(data[section]), ""]
    RENDERED.write_text("\n".join(lines), encoding="utf-8")
    return str(RENDERED)
