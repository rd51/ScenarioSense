"""One logging setup for every layer: console + rotating file under logs/."""

from __future__ import annotations

import logging
import logging.handlers

from . import paths

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def setup_logging(level: int = logging.INFO) -> None:
    global _configured
    if _configured:
        return
    paths.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("scenariosense")
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)-7s %(name)s: %(message)s"))
    fileh = logging.handlers.RotatingFileHandler(
        paths.LOGS_DIR / "scenariosense.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    fileh.setFormatter(logging.Formatter(_FMT))
    root.addHandler(console)
    root.addHandler(fileh)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"scenariosense.{name}")
