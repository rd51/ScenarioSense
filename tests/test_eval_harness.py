"""Decision rules H1-H6c and the protocol guard, on synthetic data whose answer is known in advance."""

import copy

import numpy as np
import pandas as pd
import pytest

from scenariosense.eval import harness as H
from scenariosense.eval import prereg


@pytest.fixture(scope="module")
def proto():
    p = H.open_protocol("synthetic")
    data = copy.deepcopy(p.data)
    data["global"]["bootstrap"]["resamples"] = 2000          # test speed only; the protocol itself says 10,000
    return H.Protocol(data, p.sha256, "synthetic")


def _syn(n, start="2025-01-01"):
    return pd.DataFrame({"action_date": pd.date_range(start, periods=n, freq="D"), "date_precision": "day",
                         "is_synthetic": True, "regulator": "SYN"})


# ----------------------------------------------------------------------------- guard


def test_real_mode_refuses_until_the_team_approves():
    with pytest.raises(prereg.PreregError, match="sign off"):
        H.open_protocol("real")


def test_protocol_is_bound_to_the_locked_yaml():
    p = H.open_protocol("synthetic")
    assert H.check_bindings(p.data) == [] and p.boot["resamples"] == 10_000 and p.boot["seed"] == 42
    changed = copy.deepcopy(p.data)
    changed["hypotheses"]["H5"]["calibration"] = changed["hypotheses"]["H5"]["calibration"].replace("10 percentage",
                                                                                                    "5 percentage")
    assert any("H5.calibration" in m for m in H.check_bindings(changed))


def test_data_guards(proto):
    real = _syn(3).assign(is_synthetic=False)
    with pytest.raises(H.ProtocolError, match="refuses real events"):
        H.check_data(proto, real)
    with pytest.raises(H.ProtocolError, match="weak labels"):
        H.check_data(proto, _syn(3), labels_source=["weak_keyword_v1"])
    with pytest.raises(H.ProtocolError, match="LLM cutoff"):
        H.check_data(proto, _syn(3, "2024-08-30"), llm_involved=True)
    with pytest.raises(H.ProtocolError, match="L3"):
        H.check_data(proto, _syn(3).assign(regulator=["OCC", "DFSA", "FRB"]), trains_severity=True)
    H.check_data(proto, _syn(3), llm_involved=True)          # post-cutoff synthetic rows pass


def test_synthetic_results_are_never_logged(proto):
    r = H.HypothesisResult("H1", "supported", "rule", mode="synthetic")
    with pytest.raises(H.ProtocolError, match="freeze"):
        H.log_result(r)


# ----------------------------------------------------------------------------- H1


def _labels(rng, n, acc, truth, classes):
    wrong = rng.choice(classes, n)
    return np.where(rng.random(n) < acc, truth, wrong)


def test_h1_better_model_supported_equal_model_not(proto):
    rng = np.random.default_rng(0)
    classes = np.array(["CPBP", "EF", "IF", "EDPM"])
    y = rng.choice(classes, 400)
    good = H.decide_h1(proto, y, {"DL-1": _labels(rng, 400, 0.9, y, classes),
                                  "SVM": _labels(rng, 400, 0.6, y, classes)}, test_set="US gold dev")
    assert good.outcome == "supported" and good.details["bootstrap"]["one_sided_lower"] > 0.03
    same = H.decide_h1(proto, y, {"DL-1": _labels(rng, 400, 0.6, y, classes),
                                  "SVM": _labels(rng, 400, 0.6, y, classes)}, test_set="US gold dev")
    assert same.outcome == "not_supported"


def test_h1_uae_set_with_too_few_classes_is_uninformative(proto):
    y = ["CPBP"] * 50 + ["EF"] * 5 + ["IF"] * 4
    r = H.decide_h1(proto, y, {"DL-1": y, "SVM": ["CPBP"] * 59})
    assert r.outcome == "uninformative" and "US gold dev" in r.details["note"]


# ----------------------------------------------------------------------------- H2


def test_h2_conditional_tail_beats_unconditional(proto):
    rng = np.random.default_rng(1)
    n = 6000
    scale = np.exp(rng.normal(0, 1, n))                       # covariate-driven scale
    y = scale * (rng.pareto(2.0, n) + 1)
    q_true = scale * (0.01 ** (-1 / 2.0))                     # exact conditional 99% quantile
    q_flat = np.full(n, np.quantile(y, 0.99))
    fold = np.repeat([2019, 2020, 2021], n // 3)
    r = H.decide_h2(proto, y, {"neural": q_true, "unconditional": q_flat}, "neural", fold,
                    fold_exceedances={2019: 120, 2020: 130, 2021: 30})
    assert r.outcome == "supported"
    assert r.details["insufficient_tail_data_folds"] == ["2021"]          # < 50 exceedances: excluded, reported
    assert r.details["kupiec_99"]["p_value"] >= 0.05


def test_h2_badly_calibrated_model_fails_kupiec(proto):
    rng = np.random.default_rng(2)
    n = 4000
    scale = np.exp(rng.normal(0, 1, n))
    y = scale * (rng.pareto(2.0, n) + 1)
    q_low = scale * (0.05 ** (-1 / 2.0))                      # this is the 95% quantile, sold as the 99%
    r = H.decide_h2(proto, y, {"neural": q_low, "flat": np.full(n, np.quantile(y, 0.99))}, "neural",
                    np.repeat([1, 2], n // 2), fold_exceedances={1: 80, 2: 80})
    assert r.outcome == "not_supported" and r.details["kupiec_99"]["p_value"] < 0.05


def test_h2_no_fold_with_enough_tail_is_not_testable(proto):
    r = H.decide_h2(proto, [1, 2, 3], {"m": [1, 1, 1], "c": [2, 2, 2]}, "m", [1, 1, 1], fold_exceedances={1: 10})
    assert r.outcome == "not_testable"


# ----------------------------------------------------------------------------- H3 / H4


def test_h3_rule(proto):
    rng = np.random.default_rng(3)
    origin = np.repeat([2016, 2017, 2018, 2019, 2020], 200)
    d = rng.normal(0.05, 0.3, 1000)
    assert H.decide_h3(proto, d, origin, 0.6, 0.8, overdispersion={"p": 0.001}).outcome == "supported"
    assert H.decide_h3(proto, d, origin, 0.9, 1.1).outcome == "not_supported"        # branching CI reaches 1
    r = H.decide_h3(proto, rng.normal(0, 0.3, 1000), origin, 0.5, 0.7)
    assert r.outcome == "not_supported" and "NOT RUN" in str(r.details["overdispersion_prerequisite"])


def test_h4_rule(proto):
    rng = np.random.default_rng(4)
    classes = ["CPBP", "EF", "IF", "EDPM"]
    p = np.array([0.6, 0.2, 0.1, 0.1])
    realised = rng.choice(classes, 300, p=p)
    good = H.decide_h4(proto, realised, {"reweighted": p, "uae_only": [0.25] * 4,
                                         "us_unweighted": [0.1, 0.2, 0.6, 0.1]}, classes)
    assert good.outcome == "supported"
    tie = H.decide_h4(proto, realised, {"reweighted": p, "uae_only": p * 0.999 + 0.00025}, classes)
    assert tie.outcome == "not_supported"


# ----------------------------------------------------------------------------- H5


def _h5_inputs(n, rng, edge=0.25):
    base = rng.uniform(0.2, 0.6, n)
    per = {m: {"ScenarioSense": np.clip(base + edge, 0, 1), "checklist": base, "single LLM": base - 0.05}
           for m in ("completeness", "traceability", "regulatory_fit")}
    per["completeness"]["ScenarioSense"][0] = np.nan            # an event with an empty gold set is not scored
    return per


def test_h5_not_testable_below_30_events(proto):
    r = H.decide_h5(proto, _syn(29), _h5_inputs(29, np.random.default_rng(5)))
    assert r.outcome == "not_testable"


def test_h5_supported_needs_calibration(proto):
    rng = np.random.default_rng(6)
    ev, per = _syn(40), _h5_inputs(40, rng)
    no_cal = H.decide_h5(proto, ev, per)
    assert no_cal.outcome == "not_decided" and all(v["reject"] for v in no_cal.details["holm"].values())
    cov_ok = {"ScenarioSense": rng.random(60) < 0.9, "checklist": rng.random(60) < 0.6}
    assert H.decide_h5(proto, ev, per, coverage=cov_ok).outcome == "supported"
    cov_bad = {"ScenarioSense": rng.random(60) < 0.4, "checklist": rng.random(60) < 0.9}
    assert H.decide_h5(proto, ev, per, coverage=cov_bad).outcome == "not_supported"
    no_edge = H.decide_h5(proto, ev, _h5_inputs(40, rng, edge=0.0), coverage=cov_ok)
    assert no_edge.outcome == "not_supported"


def test_h5_refuses_pre_cutoff_events(proto):
    with pytest.raises(H.ProtocolError, match="LLM cutoff"):
        H.decide_h5(proto, _syn(40, "2024-08-01"), _h5_inputs(40, np.random.default_rng(7)))


# ----------------------------------------------------------------------------- H6


def test_h6a_b_c(proto):
    rng = np.random.default_rng(8)
    n = 60
    comp = {"7-agent": rng.uniform(0.6, 0.9, n), "3-agent": rng.uniform(0.45, 0.65, n),
            "single LLM": rng.uniform(0.2, 0.4, n)}
    stab = {"7-agent": rng.uniform(0.8, 0.95, n), "3-agent": rng.uniform(0.6, 0.75, n),
            "single LLM": rng.uniform(0.3, 0.5, n)}
    assert H.decide_h6a(proto, {k: comp[k] for k in ("7-agent", "single LLM")},
                        {k: stab[k] for k in ("7-agent", "single LLM")}).outcome == "supported"
    assert H.decide_h6c(proto, comp, stab).outcome == "supported"
    swapped = {**comp, "3-agent": comp["7-agent"], "7-agent": comp["3-agent"]}
    assert H.decide_h6c(proto, swapped, stab).outcome == "not_supported"

    y = np.array([1] * 30 + [0] * 30)
    delta = np.where(y == 1, rng.uniform(0.2, 0.5, 60), rng.uniform(0.0, 0.25, 60))
    agree = rng.uniform(0.5, 1.0, 60)                                     # agreement carries no signal
    r = H.decide_h6b(proto, y, delta, agree)
    assert r.outcome == "supported" and "design_deviation" not in r.details
    assert H.decide_h6b(proto, y[:40], delta[:40], agree[:40]).details["design_deviation"]
