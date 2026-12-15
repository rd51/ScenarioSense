"""Metrics exactly as pre-registered (prereg/preregistration.yaml). Pure functions, no I/O, no model code.

H1  macro_f1 (classes present in the gold test set), per-class F1, ECE, informativeness rule
H2  pinball loss at tau, VaR exceedances (Kupiec lives in stats.py)
H3  dispersion index + Cameron-Trivedi overdispersion test (prerequisite); log-lik per event is the model's
H4  Jensen-Shannon divergence, base 2
H5  failure-path recall, article-set recall, traceability share, band coverage
H6  composite distance d (four parts, weights from the prereg), stability = 1 - mean pairwise d, ROC-AUC
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

# ----------------------------------------------------------------------------- H1


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] | None = None) -> float:
    """Macro-F1 over the classes PRESENT IN THE GOLD TEST SET (default), not over every possible Basel class."""
    from sklearn.metrics import f1_score

    labels = sorted(set(y_true)) if labels is None else list(labels)
    return float(f1_score(list(y_true), list(y_pred), labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    from sklearn.metrics import f1_score

    labels = sorted(set(y_true))
    return dict(zip(labels, map(float, f1_score(list(y_true), list(y_pred), labels=labels, average=None,
                                                zero_division=0))))


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def expected_calibration_error(prob: np.ndarray, y_true_idx: Sequence[int], n_bins: int = 10) -> float:
    """ECE on the top-class confidence, equal-width bins. prob: (n, K) rows summing to 1."""
    prob = np.asarray(prob, float)
    conf, pred = prob.max(1), prob.argmax(1)
    return top_label_ece(conf, pred == np.asarray(y_true_idx), n_bins)


def top_label_ece(conf: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """ECE from the confidence a system states for its own label (e.g. an LLM's reported confidence)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


@dataclass
class Informativeness:
    informative: bool
    classes_with_min: list[str]
    counts: dict[str, int]
    rule: str = "UAE macro-F1 informative iff >= 3 classes have >= 5 gold events each"


def h1_informativeness(y_true: Sequence[str], min_classes: int = 3, min_per_class: int = 5) -> Informativeness:
    counts = {k: int(v) for k, v in zip(*np.unique(np.asarray(y_true), return_counts=True))}
    ok = sorted(k for k, v in counts.items() if v >= min_per_class)
    return Informativeness(len(ok) >= min_classes, ok, counts)


# ----------------------------------------------------------------------------- H2


def pinball_loss(y: Sequence[float], q: Sequence[float], tau: float) -> float:
    """Mean quantile (pinball) loss: tau*(y-q) if y >= q else (1-tau)*(q-y). q = predicted tau-quantile per event."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    u = y - q
    return float(np.mean(np.maximum(tau * u, (tau - 1) * u)))


def var_exceedances(y: Sequence[float], var: Sequence[float]) -> tuple[int, int]:
    """(number of y strictly above the predicted VaR, n)."""
    y, var = np.asarray(y, float), np.asarray(var, float)
    return int((y > var).sum()), int(len(y))


# ----------------------------------------------------------------------------- H3


def dispersion_index(counts: Sequence[float]) -> float:
    """Variance / mean of (monthly) counts; 1 under Poisson, > 1 = overdispersion."""
    c = np.asarray(counts, float)
    return float(c.var(ddof=1) / c.mean()) if c.mean() > 0 else float("nan")


def cameron_trivedi(counts: Sequence[float], mu: Sequence[float] | None = None) -> dict:
    """Cameron & Trivedi (1990) regression test of Var = mu + alpha*mu^2, H0 alpha = 0, one-sided (alpha > 0).

    Auxiliary OLS without intercept: ((y - mu)^2 - y) / mu = alpha * mu + e. mu defaults to the sample mean
    (homogeneous Poisson); pass fitted means for a covariate model.
    """
    y = np.asarray(counts, float)
    mu = np.full_like(y, y.mean()) if mu is None else np.asarray(mu, float)
    z = ((y - mu) ** 2 - y) / mu
    x = mu
    alpha = float((x @ z) / (x @ x))
    resid = z - alpha * x
    n = len(y)
    se = math.sqrt(float(resid @ resid) / (n - 1) / float(x @ x))
    t = alpha / se if se > 0 else float("inf")
    return {"alpha": alpha, "t": float(t), "p_one_sided": float(sps.t.sf(t, df=n - 1)), "n": n,
            "dispersion_index": dispersion_index(y)}


def loglik_per_event(total_loglik: float, n_events: int) -> float:
    return float(total_loglik / n_events) if n_events else float("nan")


# ----------------------------------------------------------------------------- H4


def jsd(p: Sequence[float], q: Sequence[float]) -> float:
    """Jensen-Shannon divergence, base 2 (0..1). Inputs are normalised; zeros allowed."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("JSD needs two non-empty distributions")
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mix(labels: Iterable[str], classes: Sequence[str], laplace: float = 0.0) -> np.ndarray:
    """Empirical class mix over `classes` (Laplace alpha optional, as in the H4 UAE-only comparator)."""
    labels = list(labels)
    c = np.array([sum(1 for x in labels if x == k) for k in classes], float) + laplace
    return c / c.sum()


# ----------------------------------------------------------------------------- H5 / H6a


def set_recall(gold: Iterable[str], predicted: Iterable[str]) -> float | None:
    """Share of the gold set found in the prediction. None when the gold set is empty (excluded, not scored 1)."""
    g = set(gold)
    if not g:
        return None
    return len(g & set(predicted)) / len(g)


def mean_set_recall(golds: Sequence[Iterable[str]], preds: Sequence[Iterable[str]]) -> tuple[float, int]:
    """(mean recall over events with a non-empty gold set, number of such events)."""
    r = [x for x in (set_recall(g, p) for g, p in zip(golds, preds)) if x is not None]
    return (float(np.mean(r)) if r else float("nan")), len(r)


def article_ids(articles: Iterable[str], level: str = "article") -> set[str]:
    """Compare C 1/2026 references at article level by default ('8.9' and '8' both -> '8')."""
    return {str(a).split(".")[0] for a in articles} if level == "article" else {str(a) for a in articles}


def traceability(claims_supported: Sequence[bool]) -> float:
    """Share of a card's claims whose retrievable source supports the claim (annotator-verified booleans)."""
    c = list(claims_supported)
    return float(np.mean(c)) if c else float("nan")


def band_coverage(y: Sequence[float], lo: Sequence[float], hi: Sequence[float]) -> tuple[float, int]:
    """Empirical coverage of a severity band, and n. Calibration is NOT ASSESSABLE below 10 events (prereg H5)."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    n = len(y)
    return (float(np.mean((y >= lo) & (y <= hi))) if n else float("nan")), n


# ----------------------------------------------------------------------------- H6: composite distance d


@dataclass(frozen=True)
class CardView:
    """The four parts of a scenario card that d compares."""
    event_type: str | None
    band_mid: float | None          # severity/frequency band mid-point (> 0)
    articles: frozenset[str]
    risk_rating: int | None         # 1..5


DEFAULT_WEIGHTS = {"event_type": 0.25, "severity_frequency": 0.25, "articles": 0.25, "risk_rating": 0.25}


def jaccard_distance(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    return 0.0 if not a and not b else 1 - len(a & b) / len(a | b)


def composite_distance(a: CardView, b: CardView, weights: dict[str, float] | None = None) -> float:
    """d in [0, 1] per prereg `composite_distance_d`. A part missing on either card counts as maximal disagreement
    (1) unless missing on both (0): silence is not agreement with a claim."""
    w = weights or DEFAULT_WEIGHTS

    def both_none(x, y):
        return x is None and y is None

    et = 0.0 if a.event_type == b.event_type else 1.0
    if a.band_mid is None or b.band_mid is None:
        sf = 0.0 if both_none(a.band_mid, b.band_mid) else 1.0
    else:
        sf = min(1.0, abs(math.log10(a.band_mid) - math.log10(b.band_mid)))
    ar = jaccard_distance(a.articles, b.articles)
    if a.risk_rating is None or b.risk_rating is None:
        rr = 0.0 if both_none(a.risk_rating, b.risk_rating) else 1.0
    else:
        rr = abs(a.risk_rating - b.risk_rating) / 4
    return float(w["event_type"] * et + w["severity_frequency"] * sf + w["articles"] * ar + w["risk_rating"] * rr)


def stability(cards: Sequence[CardView], weights: dict[str, float] | None = None) -> float:
    """1 - mean pairwise d across reruns (prereg H6a: 5 reruns, seeds 42-46)."""
    if len(cards) < 2:
        raise ValueError("stability needs >= 2 reruns")
    return 1 - float(np.mean([composite_distance(x, y, weights) for x, y in itertools.combinations(cards, 2)]))


def roc_auc(y_true: Sequence[int], score: Sequence[float]) -> float:
    """ROC-AUC via the Mann-Whitney rank formula (ties get average ranks) - equals sklearn's roc_auc_score and is
    fast enough for 10,000 bootstrap resamples."""
    y = np.asarray(y_true, int)
    r = sps.rankdata(np.asarray(score, float))
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
