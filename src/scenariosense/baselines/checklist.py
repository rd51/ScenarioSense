"""Expert checklist: the H5 comparator "a fixed instrument written by the team BEFORE seeing post-cutoff events
(Basel L1/L2 + C 1/2026 articles), versioned and hashed" (prereg H5).

The CONTENT lives in config/checklist/expert_checklist_v1.yaml and is written by the team. This module only
  - validates it against the shared vocabularies (Basel L1/L2, failure_paths_v1 codes, the confirmed C 1/2026
    article index of the UAE profile),
  - freezes it (a lock file with its SHA-256 and the freeze time; any later edit needs a v2 file), and
  - applies it to a trigger: given the event type (and optionally L2 and the trigger text), it returns the failure
    paths, articles and control questions the checklist lists - deterministically, with no model and no numbers.

Who supplies the event type is recorded on every card: `analyst` (a team member reads the trigger and picks the
Basel type - how a checklist is used in practice) or `dl1` (DL-1's prediction). `gold` is refused: handing the
checklist the gold label would give it the answer the other comparators have to find.
A checklist card has no severity band and no risk rating: H5 calibration is NOT ASSESSABLE for this comparator.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from .. import paths
from ..data.annotation import failure_path_codes
from ..data.basel import BASEL_L1
from ..eval import harness as H
from ..eval.metrics import CardView
from ..gcc.profile import load_profile

CHECKLIST = paths.CONFIG_DIR / "checklist" / "expert_checklist_v1.yaml"
STATUSES = ("template_not_written", "team_written")
EVENT_TYPE_SOURCES = ("analyst", "dl1")
KIND = "baseline_expert_checklist"


class ChecklistError(ValueError):
    pass


def lock_path(path: Path) -> Path:
    return Path(path).with_suffix(".lock.json")


def sha256(path: Path) -> str:
    """SHA-256 of the file with line endings normalised to LF: the same checklist hashes the same on every
    teammate's machine, whatever git's core.autocrlf does to the working copy."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(path: Path = CHECKLIST) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ============================================================================= validation


def validate(cl: dict, require_written: bool = False) -> tuple[list[str], list[str]]:
    """(errors, warnings). Vocabulary errors always count; completeness is required only when `require_written`."""
    errors, warnings = [], []
    if cl.get("status") not in STATUSES:
        errors.append(f"status must be one of {STATUSES}")
    fps = set(failure_path_codes())
    index = load_profile(cl.get("jurisdiction", "UAE")).regulatory.article_index
    ets = cl.get("event_types") or {}
    if set(ets) != set(BASEL_L1):
        errors.append(f"event_types must be exactly the Basel L1 codes {sorted(BASEL_L1)}; got {sorted(ets)}")

    def check(where: str, entry: dict) -> int:
        n = 0
        for k in ("failure_paths", "articles", "questions"):
            if not isinstance(entry.get(k, []), list):
                errors.append(f"{where}.{k} must be a list")
        for fp in entry.get("failure_paths", []) or []:
            if fp not in fps:
                errors.append(f"{where}: {fp!r} is not a failure_paths_v1 code")
        for a in entry.get("articles", []) or []:
            art = index.get(str(a))
            if art is None or not art.mappable:
                errors.append(f"{where}: article {a!r} is not in the confirmed C 1/2026 index")
        for q in entry.get("questions", []) or []:
            if not isinstance(q, str) or not q.strip():
                errors.append(f"{where}: every question must be non-empty text")
        n += len(entry.get("failure_paths") or []) + len(entry.get("articles") or [])
        return n

    filled = 0
    for code, e in ets.items():
        e = e or {}
        if code in BASEL_L1 and e.get("name") != BASEL_L1[code]:
            errors.append(f"{code}.name must be Basel's name {BASEL_L1[code]!r}")
        n = check(code, e)
        for l2, sub in (e.get("L2") or {}).items():
            n += check(f"{code}.L2.{l2}", sub or {})
        filled += n
        if n == 0:
            warnings.append(f"{code}: no failure paths or articles listed (the checklist flags nothing for it)")
    ids = [r.get("id") for r in cl.get("keyword_rules") or []]
    if len(ids) != len(set(ids)) or any(not i for i in ids):
        errors.append("keyword_rules need unique, non-empty ids")
    for r in cl.get("keyword_rules") or []:
        if not r.get("any_of") or not all(isinstance(s, str) and s.strip() for s in r["any_of"]):
            errors.append(f"keyword rule {r.get('id')}: any_of needs non-empty phrases")
        filled += check(f"keyword_rules.{r.get('id')}", r)
    if require_written:
        if cl.get("status") != "team_written":
            errors.append("status must be 'team_written' (the team, not the build, writes the checklist)")
        if not cl.get("authors"):
            errors.append("authors must name the team members who wrote it")
        try:
            dt.date.fromisoformat(str(cl.get("written_on")))
        except ValueError:
            errors.append("written_on must be a YYYY-MM-DD date")
        if filled == 0:
            errors.append("the checklist lists no failure paths or articles at all")
    return errors, warnings


# ============================================================================= freeze


def freeze(path: Path = CHECKLIST) -> dict:
    """Write the lock (SHA-256, freeze time, authors). Re-freezing identical content returns the existing lock;
    a changed file after a freeze is refused - write expert_checklist_v2.yaml instead."""
    path = Path(path)
    cl = load(path)
    errors, warnings = validate(cl, require_written=True)
    if errors:
        raise ChecklistError("cannot freeze: " + "; ".join(errors))
    lp, now_sha = lock_path(path), sha256(path)
    if lp.exists():
        lock = json.loads(lp.read_text(encoding="utf-8"))
        if lock["sha256"] == now_sha:
            return lock
        raise ChecklistError(f"{path.name} changed after it was frozen on {lock['frozen_at']}; a frozen checklist "
                             "is never edited - write the next version as a new file")
    lock = {"file": path.name, "version": cl.get("version"), "sha256": now_sha, "authors": cl["authors"],
            "written_on": str(cl["written_on"]), "warnings": warnings,
            "frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "condition": "frozen before the team reads post-cutoff UAE test events (prereg H5)"}
    lp.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def verify(path: Path = CHECKLIST) -> dict:
    path, lp = Path(path), lock_path(path)
    now = sha256(path)
    if not lp.exists():
        return {"frozen": False, "matches": False, "sha256_now": now, "sha256_locked": None}
    lock = json.loads(lp.read_text(encoding="utf-8"))
    return {"frozen": True, "matches": lock["sha256"] == now, "sha256_now": now, "sha256_locked": lock["sha256"],
            "frozen_at": lock["frozen_at"]}


# ============================================================================= apply


@dataclass
class ChecklistCard:
    event_id: str
    kind: str = KIND
    event_type: str | None = None
    event_type_source: str | None = None
    l2: list[str] = field(default_factory=list)
    failure_paths: list[str] = field(default_factory=list)
    articles: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)
    band_low_usd: None = None
    band_high_usd: None = None
    risk_rating: None = None
    numbers_from: str = "none - a checklist produces no numbers (H5 calibration: NOT ASSESSABLE for it)"
    checklist_sha256: str = ""
    frozen: bool = False
    problems: list[str] = field(default_factory=list)

    def view(self) -> CardView:
        return CardView(self.event_type, None, frozenset(self.articles), None)

    def as_dict(self) -> dict:
        return asdict(self)


def _add(card: ChecklistCard, entry: dict) -> None:
    for k in ("failure_paths", "articles", "questions"):
        cur = getattr(card, k)
        cur.extend(str(v) for v in entry.get(k) or [] if str(v) not in cur)


def apply(cl: dict, event_id: str, event_type: str | None, event_type_source: str, *, l2: list[str] | None = None,
          trigger_text: str | None = None, sha: str = "", frozen: bool = False) -> ChecklistCard:
    if event_type_source not in EVENT_TYPE_SOURCES:
        raise ChecklistError(f"event_type_source must be one of {EVENT_TYPE_SOURCES} - 'gold' would hand the "
                             "checklist the answer the other comparators have to find")
    card = ChecklistCard(event_id, event_type=event_type, event_type_source=event_type_source,
                         checklist_sha256=sha, frozen=frozen)
    if event_type is None:
        card.problems.append("no event type given: the checklist flags nothing by type")
    elif event_type not in cl["event_types"]:
        card.problems.append(f"{event_type!r} is not a Basel L1 code")
        card.event_type = None
    else:
        entry = cl["event_types"][event_type]
        _add(card, entry)
        for sub in l2 or []:
            if sub in (entry.get("L2") or {}):
                card.l2.append(sub)
                _add(card, entry["L2"][sub])
            else:
                card.problems.append(f"{sub!r} is not an L2 entry of {event_type}")
    text = (trigger_text or "").casefold()
    for r in cl.get("keyword_rules") or []:
        if text and any(p.casefold() in text for p in r["any_of"]):
            card.matched_rules.append(r["id"])
            _add(card, r)
    return card


class ChecklistBaseline:
    """Applies the checklist to a batch of triggers behind the harness protocol. A real run needs a frozen,
    unmodified checklist; a synthetic run accepts the template (for self-tests)."""

    def __init__(self, path: Path = CHECKLIST):
        self.path = Path(path)
        self.cl = load(self.path)
        self.state = verify(self.path)

    def assess(self, proto: H.Protocol, df: pd.DataFrame, event_types: dict[str, dict], *, text_col: str = "text",
               id_col: str = "event_id") -> list[ChecklistCard]:
        """event_types: event_id -> {"event_type": code, "source": "analyst" | "dl1", "l2": [...]}."""
        H.check_data(proto, df)
        if proto.mode == "real" and not (self.state["frozen"] and self.state["matches"]):
            raise ChecklistError("a real H5 run needs the checklist frozen and unmodified "
                                 f"(frozen={self.state['frozen']}, matches={self.state['matches']})")
        errors, _ = validate(self.cl, require_written=proto.mode == "real")
        if errors:
            raise ChecklistError("checklist invalid: " + "; ".join(errors))
        out = []
        for _, row in df.iterrows():
            spec = event_types.get(row[id_col], {})
            out.append(apply(self.cl, row[id_col], spec.get("event_type"), spec.get("source", "analyst"),
                             l2=spec.get("l2"), trigger_text=row.get(text_col), sha=self.state["sha256_now"],
                             frozen=self.state["frozen"] and self.state["matches"]))
        return out
