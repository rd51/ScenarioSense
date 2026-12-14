"""H4 event-type mixes.

Comparators (prereg H4):
    uae_only_mix     empirical Basel L1 mix of earlier UAE gold events, Laplace alpha = 1
    us_unweighted    plain US mix
The method under test:
    reweighted_mix   US mix with importance weights w(sector) = p_UAE(sector) / p_US(sector) (Laplace alpha = 1,
                     capped at 10); effective sample size reported. Assumes P(type | sector) is shared by US and UAE
                     - `stability_jsd` measures that assumption per sector (reported, prereg H4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..eval.metrics import jsd, mix
from . import load_config


def uae_only_mix(uae_labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    return mix(uae_labels, classes, laplace=load_config()["H4"]["laplace_alpha"])


def us_unweighted(us_labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    return mix(us_labels, classes)


@dataclass
class Reweighted:
    mix: np.ndarray
    weights_by_sector: dict[str, float]
    capped_sectors: list[str]
    effective_sample_size: float
    n: int


def reweighted_mix(us_labels: Sequence[str], us_sectors: Sequence[str], uae_sectors: Sequence[str],
                   classes: Sequence[str]) -> Reweighted:
    cfg = load_config()["H4"]
    a, cap = cfg["laplace_alpha"], cfg["weight_cap"]
    sectors = sorted(set(us_sectors) | set(uae_sectors))
    p_us = mix(us_sectors, sectors, laplace=a)
    p_uae = mix(uae_sectors, sectors, laplace=a)
    raw = dict(zip(sectors, p_uae / p_us))
    w_sec = {s: min(v, cap) for s, v in raw.items()}
    w = np.array([w_sec[s] for s in us_sectors])
    lab = np.asarray(us_labels)
    m = np.array([w[lab == k].sum() for k in classes])
    return Reweighted(m / m.sum(), w_sec, sorted(s for s, v in raw.items() if v > cap),
                      float(w.sum() ** 2 / (w ** 2).sum()), len(w))


def stability_jsd(labels_us: Sequence[str], sectors_us: Sequence[str], labels_uae: Sequence[str],
                  sectors_uae: Sequence[str], classes: Sequence[str], min_per_side: int = 5) -> pd.DataFrame:
    """Within-sector JSD between US and UAE type mixes (the transfer assumption), for sectors with enough events."""
    us = pd.DataFrame({"y": labels_us, "s": sectors_us})
    ua = pd.DataFrame({"y": labels_uae, "s": sectors_uae})
    rows = []
    for s in sorted(set(us.s) & set(ua.s)):
        a, b = us.y[us.s == s], ua.y[ua.s == s]
        if len(a) >= min_per_side and len(b) >= min_per_side:
            rows.append({"sector": s, "n_us": len(a), "n_uae": len(b),
                         "jsd": jsd(mix(a, classes, 0.5), mix(b, classes, 0.5))})
    return pd.DataFrame(rows, columns=["sector", "n_us", "n_uae", "jsd"])
