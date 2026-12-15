"""Reproducibility primitives: fixed seeds, content hashes, MLflow tracking setup."""

from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

from . import paths
from .config import get_settings


def seed_everything(seed: int | None = None) -> int:
    seed = get_settings().RANDOM_SEED if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:  # torch is only needed from the DL phase on
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


TEXT_HASH_METHOD = "sha256 of the file with CRLF -> LF"


def sha256_text_file(path: Path) -> str:
    """SHA-256 of a TEXT file with line endings normalised to LF. Use it for hashed instruments (pre-registration,
    configs): git's core.autocrlf rewrites working copies to CRLF on some machines, and a raw-byte hash would then
    differ between teammates for identical content."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mlflow_dir() -> Path | None:
    uri = get_settings().MLFLOW_TRACKING_URI
    if "://" in uri or uri.startswith("sqlite:"):
        return None
    p = Path(uri)
    p = (p if p.is_absolute() else (paths.ROOT / p)).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def mlflow_tracking_uri() -> str:
    """MLFLOW_TRACKING_URI from settings.

    A bare directory (the default ./mlruns) becomes a SQLite store inside it (mlruns/mlflow.db): MLflow >= 3
    refuses new writes to the plain file store ("maintenance mode"), and SQLite keeps everything local."""
    d = _mlflow_dir()
    if d is None:
        return get_settings().MLFLOW_TRACKING_URI
    return f"sqlite:///{(d / 'mlflow.db').as_posix()}"


def mlflow_setup(experiment: str):
    """Point MLflow at the project store and select (or create) an experiment. Returns the module."""
    import mlflow

    mlflow.set_tracking_uri(mlflow_tracking_uri())
    if mlflow.get_experiment_by_name(experiment) is None:
        d = _mlflow_dir()
        art = (d / "artifacts" / experiment).as_uri() if d else None
        mlflow.create_experiment(experiment, artifact_location=art)
    mlflow.set_experiment(experiment)
    return mlflow
