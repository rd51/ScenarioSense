"""H1 lexical baselines: TF-IDF (word 1-2 + char 2-5) + linear SVM, and Complement naive Bayes, on the same
features. The regularisation strength is chosen on a validation split by macro-F1 (config/baselines.yaml).

Translate-train (prereg H1 fairness): these models cannot transfer Chinese -> English, so they must be trained on
P-COLD text machine-translated to English by the pinned MT model. `fit` refuses CJK text to make that impossible
to skip by accident.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from ..eval.metrics import macro_f1
from . import config_sha256, load_config

_CJK = re.compile(r"[㐀-鿿豈-﫿]")


def _features(cfg: dict):
    from sklearn.feature_extraction.text import TfidfVectorizer

    w, c = cfg["tfidf"]["word"], cfg["tfidf"]["char"]
    word = TfidfVectorizer(analyzer="word", ngram_range=tuple(w["ngram_range"]), min_df=w["min_df"],
                           sublinear_tf=w["sublinear_tf"], lowercase=w["lowercase"])
    char = TfidfVectorizer(analyzer=c["analyzer"], ngram_range=tuple(c["ngram_range"]), min_df=c["min_df"],
                           sublinear_tf=c["sublinear_tf"], lowercase=c["lowercase"])
    return word, char


@dataclass
class TextBaseline:
    """kind: 'svm' | 'cnb'. Fit with explicit train / validation splits; predict returns Basel L1 codes."""
    kind: str
    chosen: dict = field(default_factory=dict)
    validation_macro_f1: dict = field(default_factory=dict)
    config_sha256: str = ""

    def _model(self, value):
        if self.kind == "svm":
            from sklearn.svm import LinearSVC

            s = load_config()["H1"]["svm"]
            return LinearSVC(C=value, class_weight=s["class_weight"], max_iter=s["max_iter"],
                             random_state=load_config()["seed"])
        if self.kind == "cnb":
            from sklearn.naive_bayes import ComplementNB

            return ComplementNB(alpha=value)
        raise ValueError("kind must be 'svm' or 'cnb'")

    def _vec(self, texts, fit=False):
        if fit:
            self._word, self._char = _features(load_config()["H1"])
            return sparse.hstack([self._word.fit_transform(texts), self._char.fit_transform(texts)]).tocsr()
        return sparse.hstack([self._word.transform(texts), self._char.transform(texts)]).tocsr()

    def fit(self, train_text: Sequence[str], train_y: Sequence[str], val_text: Sequence[str],
            val_y: Sequence[str]) -> "TextBaseline":
        bad = sum(bool(_CJK.search(t)) for t in list(train_text) + list(val_text))
        if bad:
            raise ValueError(f"{bad} text(s) contain Chinese characters: lexical baselines train on the pinned MT "
                             "translation (translate-train, prereg H1 fairness)")
        cfg = load_config()["H1"]
        grid = cfg["svm"]["C_grid"] if self.kind == "svm" else cfg["complement_nb"]["alpha_grid"]
        name = "C" if self.kind == "svm" else "alpha"
        xtr, xva = self._vec(list(train_text), fit=True), None
        xva = self._vec(list(val_text))
        scores = {}
        for v in grid:
            scores[v] = macro_f1(list(val_y), list(self._model(v).fit(xtr, list(train_y)).predict(xva)))
        best = max(scores.values())
        # ties -> the most regularised value (smaller C for SVM, larger alpha for NB)
        tied = [v for v, s in scores.items() if s == best]
        value = min(tied) if self.kind == "svm" else max(tied)
        self.chosen = {name: value}
        self.validation_macro_f1 = {str(k): v for k, v in scores.items()}
        # refit on train + validation with the chosen value
        all_text, all_y = list(train_text) + list(val_text), list(train_y) + list(val_y)
        self._clf = self._model(value).fit(self._vec(all_text, fit=True), all_y)
        self.config_sha256 = config_sha256()
        return self

    def predict(self, text: Sequence[str]) -> np.ndarray:
        return self._clf.predict(self._vec(list(text)))
