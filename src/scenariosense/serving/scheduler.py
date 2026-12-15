"""S6 live-data scheduler (config/serving.yaml `scheduler`): run whichever collection jobs are due, once.

Meant to be called on a timer - cron on Linux/macOS, Task Scheduler on Windows - e.g. hourly:
    python -m scenariosense schedule run
Each job is `python -m scenariosense <args>` with its own interval. A job listed in `after` runs after those jobs in
the same pass. Outcomes (exit code, duration, last output lines) go to the state file and the `scheduler` audit log.

Rules: a job whose arguments name anything in `never` (the SEC collector, which sends the contact email to sec.gov)
is refused; overlapping runs are refused through a lock file; the collectors themselves stop on HTTP 401/403/429.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .. import paths
from .store import load_config


class SchedulerError(RuntimeError):
    pass


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def check_jobs(cfg: dict) -> list[dict]:
    sch = cfg["scheduler"]
    jobs, names = sch["jobs"], [j["name"] for j in sch["jobs"]]
    if len(set(names)) != len(names):
        raise SchedulerError("duplicate job names")
    for j in jobs:
        bad = set(map(str, j["args"])) & set(sch.get("never", []))
        if bad:
            raise SchedulerError(f"job {j['name']} runs {sorted(bad)}, which is never scheduled (config `never`)")
        if float(j["every_hours"]) <= 0:
            raise SchedulerError(f"job {j['name']}: every_hours must be > 0")
        missing = set(j.get("after", [])) - set(names)
        if missing:
            raise SchedulerError(f"job {j['name']} runs after unknown jobs {sorted(missing)}")
    order, done = [], set()
    pending = list(jobs)
    while pending:                                    # topological order on `after`
        ready = [j for j in pending if set(j.get("after", [])) <= done]
        if not ready:
            raise SchedulerError("cycle in job `after` dependencies")
        for j in ready:
            order.append(j); done.add(j["name"]); pending.remove(j)
    return order


class Scheduler:
    def __init__(self, cfg: dict | None = None, state_path: Path | None = None, runner=None, audit=None):
        self.cfg = cfg or load_config()
        s = self.cfg["scheduler"]
        self.jobs = check_jobs(self.cfg)
        self.state_path = state_path or (paths.ROOT / s["state"])
        self.lock_path = self.state_path.with_suffix(".lock")
        self.runner = runner or self._subprocess
        self._audit = audit

    @property
    def audit(self):
        if self._audit is None:
            from ..observability.audit import AuditLog

            self._audit = AuditLog(self.cfg["scheduler"]["audit_log"])
        return self._audit

    def state(self) -> dict:
        return json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {}

    def _save(self, st: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".part")
        tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def due(self, now: dt.datetime | None = None) -> list[str]:
        now, st = now or _now(), self.state()
        out = []
        for j in self.jobs:
            last = st.get(j["name"], {}).get("last_success")
            if last is None or (now - dt.datetime.fromisoformat(last)).total_seconds() >= j["every_hours"] * 3600:
                out.append(j["name"])
        return out

    @staticmethod
    def _subprocess(args: list[str]) -> tuple[int, str]:
        p = subprocess.run([sys.executable, "-W", "ignore", "-m", "scenariosense", *args], cwd=paths.ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6 * 3600)
        return p.returncode, (p.stdout + p.stderr)

    def run(self, now: dt.datetime | None = None, dry_run: bool = False, only: list[str] | None = None) -> list[dict]:
        due = set(self.due(now))
        if only:
            unknown = set(only) - {j["name"] for j in self.jobs}
            if unknown:
                raise SchedulerError(f"unknown jobs {sorted(unknown)}")
            due = set(only)
        plan = [j for j in self.jobs if j["name"] in due]
        if dry_run or not plan:
            return [{"job": j["name"], "args": j["args"], "status": "due (dry run)"} for j in plan]
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            raise SchedulerError(f"another scheduler run holds {self.lock_path}") from None
        results, failed = [], set()
        try:
            for j in plan:
                if set(j.get("after", [])) & failed:
                    r = {"job": j["name"], "args": j["args"], "status": "skipped", "reason": "a prerequisite failed"}
                else:
                    t0 = time.time()
                    try:
                        code, out = self.runner(list(map(str, j["args"])))
                    except Exception as e:  # noqa: BLE001 - recorded as a failure, never hidden
                        code, out = -1, f"{type(e).__name__}: {e}"
                    r = {"job": j["name"], "args": j["args"], "status": "ok" if code == 0 else "failed",
                         "exit_code": code, "seconds": round(time.time() - t0, 1),
                         "output_tail": out.strip().splitlines()[-15:]}
                st = self.state()
                rec = st.setdefault(j["name"], {})
                rec["last_run"] = (now or _now()).isoformat()
                rec["last_status"] = r["status"]
                if r["status"] == "ok":
                    rec["last_success"] = rec["last_run"]
                else:
                    failed.add(j["name"])
                self._save(st)
                self.audit.append("scheduled_job", r, layer="S6", actor="scheduler", subject=j["name"])
                results.append(r)
        finally:
            self.lock_path.unlink(missing_ok=True)
        return results
