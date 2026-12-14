"""Read-only DuckDB views over the source tables (config/serving.yaml `store`).

Serves source records only - each row with its source_url - never a stored model output: every number a card shows
is computed live by the models at request time (CLAUDE.md §3 S6). Queries are parameterised; the connection is
in-memory with views over Parquet files, so nothing here can write to the data.
"""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import yaml

from .. import paths

CONFIG = paths.CONFIG_DIR / "serving.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    if hasattr(v, "tolist"):
        return v.tolist()
    return v


class Store:
    def __init__(self, cfg: dict | None = None, tables: dict[str, Path] | None = None):
        self.cfg = cfg or load_config()
        st = self.cfg["store"]
        self.tables = {k: Path(v) if Path(v).is_absolute() else paths.ROOT / v
                       for k, v in (tables or st["tables"]).items()}
        self.con = duckdb.connect(":memory:")
        self.available: dict[str, bool] = {}
        for name, f in self.tables.items():
            ok = f.exists()
            self.available[name] = ok
            if ok:
                path = str(f).replace("'", "''")
                self.con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        if self.available.get("events"):
            have = {r[0] for r in self.con.execute("DESCRIBE events").fetchall()}
            self.event_cols = [c for c in st["event_columns"] if c in have]
        else:
            self.event_cols = []

    def _require(self, name: str) -> None:
        if not self.available.get(name):
            raise LookupError(f"table {name} not available ({self.tables.get(name)}) - run build-events")

    def _rows(self, sql: str, params: list) -> list[dict]:
        cur = self.con.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [{c: _clean(v) for c, v in zip(cols, r)} for r in cur.fetchall()]

    def events(self, regulator: str | None = None, jurisdiction: str | None = None, since: str | None = None,
               until: str | None = None, q: str | None = None, limit: int = 50, offset: int = 0) -> dict:
        self._require("events")
        where, params = ["NOT coalesce(is_synthetic, false)"], []
        if regulator:
            where.append("regulator = ?"); params.append(regulator)
        if jurisdiction:
            where.append("jurisdiction LIKE ?"); params.append(f"{jurisdiction}%")
        if since:
            where.append("action_date >= CAST(? AS DATE)"); params.append(since)
        if until:
            where.append("action_date <= CAST(? AS DATE)"); params.append(until)
        if q:
            where.append("(description ILIKE ? OR entity ILIKE ?)"); params += [f"%{q}%", f"%{q}%"]
        w = " AND ".join(where)
        lim = max(1, min(int(limit), int(self.cfg["api"]["max_limit"])))
        total = self.con.execute(f"SELECT count(*) FROM events WHERE {w}", params).fetchone()[0]
        cols = ", ".join(self.event_cols)
        rows = self._rows(f"SELECT {cols} FROM events WHERE {w} ORDER BY action_date DESC NULLS LAST, event_id "
                          f"LIMIT {lim} OFFSET {max(0, int(offset))}", params)
        return {"total": int(total), "limit": lim, "offset": max(0, int(offset)), "rows": rows,
                "notes": {"amount": self.cfg["store"]["amount_note"], "label": self.cfg["store"]["label_note"]}}

    def event(self, event_id: str) -> dict | None:
        self._require("events")
        rows = self._rows(f"SELECT {', '.join(self.event_cols)} FROM events WHERE event_id = ?", [event_id])
        return rows[0] if rows else None

    def trigger_text(self, event_id: str) -> tuple[dict, str] | None:
        """The event and the text a card assesses: its decision document when one with >= 500 chars exists."""
        ev = self.event(event_id)
        if ev is None:
            return None
        text = ev.get("description") or ""
        if self.available.get("uae_documents"):
            d = self.con.execute("SELECT text FROM uae_documents WHERE source_url = ? LIMIT 1",
                                 [ev["source_url"]]).fetchone()
            if d and d[0] and len(d[0]) >= 500:
                text = d[0]
        return ev, text

    def summary(self) -> dict:
        out = {"tables": {k: {"path": str(v.relative_to(paths.ROOT)) if v.is_relative_to(paths.ROOT) else str(v),
                              "available": self.available[k]} for k, v in self.tables.items()}}
        if self.available.get("events"):
            out["events_by_regulator"] = dict(self.con.execute(
                "SELECT regulator, count(*) FROM events GROUP BY 1 ORDER BY 2 DESC").fetchall())
        return out
