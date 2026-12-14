"""Evaluation harness - splits, metrics, statistics. Synthetic data only; checked against references by hand."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from scenariosense.eval import metrics as M
from scenariosense.eval import splits as S
from scenariosense.eval.stats import holm, kupiec_pof, paired_bootstrap

# ----------------------------------------------------------------------------- splits


def _events():
    rows = [
        ("A Bank Ltd", "2019-03-10", "day", True), ("B Capital", "2019-07-01", "month", True),
        ("A Bank Limited", "2020-02-02", "day", True),                  # same institution as row 0
        ("C Exchange", "2020-05-05", "day", True), ("(anonymised)", "2020-06-06", "day", False),
        ("D Firm", "2020-12-01", "month", True),                        # month precision, wholly in 2020
        ("E LLC", "2021-01-15", "day", True), ("F", "2026-12-01", "day", True),   # after the data cut
    ]
    return pd.DataFrame(rows, columns=["entity", "action_date", "date_precision", "entity_is_named"]).assign(
        action_date=lambda d: pd.to_datetime(d.action_date))


def test_institution_key_merges_legal_suffixes():
    assert S.institution_key("A Bank Ltd") == S.institution_key("A Bank Limited.") == "a bank"
    assert S.institution_key("Mirabaud (Middle East) Limited") == S.institution_key("MIRABAUD (MIDDLE EAST) LTD")


def test_rolling_origin_no_lookahead_and_group_removal():
    df = _events()
    folds = {f.origin.year: f for f in S.rolling_origin_folds(df)}
    f20 = folds[2020]
    assert set(f20.test) == {2, 3, 4, 5} and set(f20.train) == {1}       # row 0 removed: A Bank is in the test fold
    assert f20.removed_by_grouping == 1 and f20.anonymised_in_test == 1
    for f in folds.values():
        tr, te = df.action_date[f.train], df.action_date[f.test]
        assert tr.max() < f.origin <= te.min()                            # train strictly before test
    assert 7 not in np.concatenate([f.test for f in folds.values()])     # post data-cut never enters a fold


def test_month_precision_counts_only_when_the_whole_month_is_after():
    df = pd.DataFrame({"action_date": pd.to_datetime(["2024-08-01", "2024-09-01", "2024-08-31"]),
                       "date_precision": ["month", "month", "day"]})
    assert list(S.post_cutoff(df, "2024-08-15")) == [False, True, True]
    assert list(S.post_cutoff(df, "2024-08-31")) == [False, True, False]


def test_retrieval_corpus_excludes_the_event_and_the_future():
    c = pd.DataFrame({"event_id": ["a", "b", "c"], "action_date": pd.to_datetime(["2020-01-01", "2020-06-01",
                                                                                 "2020-06-01"]),
                      "date_precision": ["day", "month", "day"]})
    assert list(S.retrieval_corpus_mask(c, pd.Timestamp("2020-06-15"), "c")) == [True, False, False]


def test_same_day_batches():
    df = pd.DataFrame({"regulator": ["VARA"] * 3 + ["DFSA"], "date_precision": ["day"] * 3 + ["month"],
                       "action_date": pd.to_datetime(["2025-01-02"] * 3 + ["2025-01-01"])})
    assert list(S.same_day_batches(df)) == [3, 3, 3, 1]


# ----------------------------------------------------------------------------- metrics


def test_macro_f1_uses_gold_classes_only():
    t = ["CPBP", "CPBP", "EF", "EF", "IF"]
    p = ["CPBP", "EF", "EF", "BDSF", "IF"]
    assert M.macro_f1(t, p) == pytest.approx(f1_score(t, p, labels=["CPBP", "EF", "IF"], average="macro"))


def test_informativeness_rule():
    assert not M.h1_informativeness(["CPBP"] * 40 + ["EF"] * 5 + ["IF"] * 4).informative
    assert M.h1_informativeness(["CPBP"] * 40 + ["EF"] * 5 + ["IF"] * 5).informative


def test_pinball_loss_by_hand():
    assert M.pinball_loss([10, 0], [0, 10], 0.99) == pytest.approx((0.99 * 10 + 0.01 * 10) / 2)


def test_ece_perfect_and_overconfident():
    assert M.expected_calibration_error(np.array([[1.0, 0.0], [0.0, 1.0]]), [0, 1]) == 0
    assert M.expected_calibration_error(np.array([[0.9, 0.1]] * 10), [1] * 10) == pytest.approx(0.9)


def test_jsd_properties():
    assert M.jsd([1, 0], [1, 0]) == 0 and M.jsd([1, 0], [0, 1]) == pytest.approx(1.0)
    assert M.jsd([0.5, 0.5], [0.9, 0.1]) == pytest.approx(M.jsd([0.9, 0.1], [0.5, 0.5]))


def test_cameron_trivedi_detects_overdispersion():
    rng = np.random.default_rng(42)
    poisson, negbin = rng.poisson(5, 400), rng.negative_binomial(2, 2 / 7, 400)     # same mean 5
    assert M.cameron_trivedi(poisson)["p_one_sided"] > 0.05
    ct = M.cameron_trivedi(negbin)
    assert ct["p_one_sided"] < 0.001 and ct["dispersion_index"] > 2


def test_set_recall_excludes_empty_gold():
    assert M.set_recall([], ["x"]) is None
    assert M.mean_set_recall([["a", "b"], [], ["c"]], [["a"], ["z"], ["c"]]) == (0.75, 2)
    assert M.article_ids(["8.9", "8", "15.2.1"]) == {"8", "15"}


def test_composite_distance_by_hand():
    a = M.CardView("CPBP", 1e6, frozenset({"7", "8"}), 4)
    b = M.CardView("EF", 1e7, frozenset({"8"}), 2)
    assert M.composite_distance(a, a) == 0
    assert M.composite_distance(a, b) == pytest.approx(0.25 * (1 + 1 + 0.5 + 0.5))
    assert M.composite_distance(a, M.CardView("CPBP", None, frozenset({"7", "8"}), 4)) == 0.25   # silence != agreement
    assert M.stability([a, a, a]) == 1.0


def test_fast_auc_equals_sklearn():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 200), np.round(rng.normal(size=200), 1)     # rounded -> ties
    assert M.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))


# ----------------------------------------------------------------------------- stats


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    x = np.random.default_rng(3).normal(1.0, 1.0, 200)
    a = paired_bootstrap(lambda i: x[i].mean(), 200, resamples=2000, seed=42)
    b = paired_bootstrap(lambda i: x[i].mean(), 200, resamples=2000, seed=42)
    assert a == b and a.ci_low < x.mean() < a.ci_high and a.one_sided_lower > a.ci_low
    se = x.std(ddof=1) / math.sqrt(200)
    assert a.ci_high - a.ci_low == pytest.approx(2 * 1.96 * se, rel=0.15)


def test_bootstrap_refuses_mostly_undefined_statistics():
    with pytest.raises(ValueError):
        paired_bootstrap(lambda i: np.nan, 10, resamples=100)


def test_stratified_bootstrap_keeps_each_stratum_size():
    seen = []
    paired_bootstrap(lambda i: seen.append(np.bincount(np.array([0] * 3 + [1] * 7)[i])) or 0.0, 10, resamples=20,
                     strata=[0] * 3 + [1] * 7)
    assert all(list(c) == [3, 7] for c in seen)


def test_holm_step_down():
    r = holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)
    assert r["a"]["reject"] and not r["c"]["reject"] and not r["b"]["reject"]     # 0.03 > 0.05/2 stops the chain
    assert r["a"]["p_holm"] == pytest.approx(0.03) and r["c"]["p_holm"] == pytest.approx(0.06)
    assert all(v["reject"] for v in holm({"a": 0.001, "b": 0.02, "c": 0.04}).values())


def test_kupiec_by_hand():
    k = kupiec_pof(1, 100, 0.01)
    assert k["lr"] == pytest.approx(0.0) and k["p_value"] == pytest.approx(1.0)
    k = kupiec_pof(8, 250, 0.01)                                   # textbook: 8 breaches in 250 days rejects at 99%
    assert k["p_value"] < 0.01
    assert kupiec_pof(0, 100, 0.01)["lr"] == pytest.approx(-2 * 100 * math.log(0.99))
