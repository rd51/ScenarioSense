"""Classical baselines on synthetic data with known answers (no real data is fitted)."""

import copy

import numpy as np
import pandas as pd
import pytest

from scenariosense.baselines import config_sha256, load_config
from scenariosense.baselines.counts import HomogeneousPoisson, LogLinearPoisson, collapse_batches, jitter_within_day
from scenariosense.baselines.mix import reweighted_mix, stability_jsd, uae_only_mix, us_unweighted
from scenariosense.baselines.tail import GamGPD, InsufficientTailData, UnconditionalGPD, cpi_adjust
from scenariosense.baselines.text import TextBaseline
from scenariosense.eval import harness as H
from scenariosense.eval.metrics import jsd, macro_f1, pinball_loss


def test_config_matches_the_preregistration():
    cfg = load_config()
    pre = H.open_protocol("synthetic").data["hypotheses"]
    assert "word 1-2 + char 2-5" in pre["H1"]["comparators"][0] and cfg["H1"]["tfidf"]["word"]["ngram_range"] == [1, 2]
    assert cfg["H1"]["tfidf"]["char"]["ngram_range"] == [2, 5] and cfg["H1"]["svm"]["class_weight"] == "balanced"
    assert "90th percentile" in pre["H2"]["threshold_u"] and cfg["H2"]["threshold_quantile"] == 0.90
    assert cfg["H2"]["min_exceedances"] == pre["H2"]["min_exceedances"]
    assert "Laplace alpha = 1, capped at 10" in pre["H4"]["reweighting"]
    assert (cfg["H4"]["laplace_alpha"], cfg["H4"]["weight_cap"]) == (1.0, 10.0)
    assert len(config_sha256()) == 64


# ----------------------------------------------------------------------------- H1

VOCAB = {"IF": "embezzled stole forged insider theft", "EF": "external fraud hackers scam phishing impostor",
         "CPBP": "misled customers suitability mis-selling disclosure aml", "EDPM": "reporting errors records "
         "reconciliation late filing processing"}


def _texts(rng, n):
    y = rng.choice(list(VOCAB), n)
    noise = "the firm said the regulator found that in the period".split()
    x = [" ".join(rng.choice(VOCAB[c].split(), 3).tolist() + rng.choice(noise, 6).tolist()) for c in y]
    return x, y


@pytest.mark.parametrize("kind", ["svm", "cnb"])
def test_text_baselines_learn_and_record_their_choice(kind):
    rng = np.random.default_rng(0)
    (xtr, ytr), (xva, yva), (xte, yte) = _texts(rng, 300), _texts(rng, 80), _texts(rng, 120)
    m = TextBaseline(kind).fit(xtr, ytr, xva, yva)
    assert macro_f1(yte, m.predict(xte)) > 0.9
    assert list(m.chosen) == (["C"] if kind == "svm" else ["alpha"]) and len(m.validation_macro_f1) >= 5
    assert m.config_sha256 == config_sha256()


def test_text_baselines_refuse_untranslated_chinese():
    with pytest.raises(ValueError, match="translate-train"):
        TextBaseline("svm").fit(["银行员工挪用资金", "fraud"] * 5, ["IF", "EF"] * 5, ["x y"], ["IF"])


# ----------------------------------------------------------------------------- H2


def _pareto(rng, n, alpha=2.0, scale=1.0):
    return scale * (rng.pareto(alpha, n) + 1)            # tail index xi = 1/alpha


def test_unconditional_gpd_recovers_the_tail():
    rng = np.random.default_rng(1)
    y = _pareto(rng, 20000)
    g = UnconditionalGPD().fit(y)
    assert g.xi == pytest.approx(0.5, abs=0.08) and g.n_exceed == 2000
    assert g.quantile(0.99)[0] == pytest.approx(0.01 ** -0.5, rel=0.08)       # true q99 = 10


def test_tail_refuses_thin_folds_and_uae():
    with pytest.raises(InsufficientTailData):
        UnconditionalGPD().fit(np.arange(100.0))          # 10 exceedances < 50
    with pytest.raises(ValueError, match="L3"):
        UnconditionalGPD().fit(np.arange(1000.0), regulators=["OCC"] * 999 + ["DFSA"])


def test_gam_gpd_learns_the_covariate_and_beats_the_flat_tail():
    rng = np.random.default_rng(2)
    n = 8000
    X = pd.DataFrame({"size": rng.normal(0, 1, n), "sector": rng.choice(["bank", "broker"], n)})
    # GPD with sigma(x): a GPD stays a GPD above any threshold, with sigma + xi*u, so sigma(x) survives
    # thresholding. (A pure Pareto would not do: above a fixed u its excess has sigma = u/alpha whatever its scale,
    # so a scale covariate shifts only the exceedance probability - which a sigma(x) model cannot see.)
    sigma = np.exp(0.8 * X["size"] + np.where(X.sector == "bank", 0.5, 0.0)).to_numpy()
    xi = 0.3
    y = sigma / xi * (rng.uniform(size=n) ** (-xi) - 1)
    tr, te = slice(0, 6000), slice(6000, None)
    gam = GamGPD(numeric=["size"], categorical=["sector"]).fit(y[tr], X.iloc[tr])
    flat = UnconditionalGPD().fit(y[tr])
    # above u the true scale is sigma(x) + xi*u; check it where exceedances actually occur (size 0..2)
    pts = pd.DataFrame({"size": [0.0, 1.0, 2.0], "sector": ["broker"] * 3})
    truth = np.exp(0.8 * pts["size"].to_numpy()) + xi * gam.u
    assert gam.sigma(pts) == pytest.approx(truth, rel=0.25)
    assert gam.xi == pytest.approx(xi, abs=0.1)
    q_gam, q_flat = gam.quantile(0.99, X.iloc[te]), flat.quantile(0.99, n - 6000)
    assert pinball_loss(y[te], q_gam, 0.99) < pinball_loss(y[te], q_flat, 0.99)


def test_cpi_adjust_by_hand():
    cpi = pd.DataFrame({"date": ["2015-06-01", "2025-12-01"], "value": [237.0, 325.0]})
    out = cpi_adjust([1_000_000], ["2015-06-17"], cpi)
    assert out[0] == pytest.approx(1_000_000 * 325 / 237)
    with pytest.raises(ValueError, match="missing"):
        cpi_adjust([1.0], ["2014-01-01"], cpi)


# ----------------------------------------------------------------------------- H3


def test_batches_and_jitter():
    d = pd.Series(pd.to_datetime(["2025-01-02"] * 10 + ["2025-01-03"]))
    b = collapse_batches(d, pd.Series(["VARA"] * 11))
    assert list(b["mark"]) == [10, 1]
    j = jitter_within_day(d)
    assert (j.dt.normalize() == d).all() and j.nunique() == 11
    assert (jitter_within_day(d) == j).all()                                 # seeded


def test_homogeneous_poisson_loglik_terms_sum_to_the_total():
    times = pd.Series(pd.date_range("2020-01-01", periods=73, freq="5D"))
    m = HomogeneousPoisson().fit(times, "2020-01-01", "2021-01-01")
    assert m.rate == pytest.approx(73 / 366)
    t = m.loglik_terms(times, "2020-01-01", "2021-01-01")
    assert t.sum() == pytest.approx(73 * np.log(m.rate) - m.rate * 366)


def _nhpp(rng, months, z, b=0.7, base=0.3):
    rows = []
    for p, zz in zip(months, z):
        lam = base * np.exp(b * zz)
        k = rng.poisson(lam * p.days_in_month)
        rows += list(p.start_time + pd.to_timedelta(rng.uniform(0, p.days_in_month, k), unit="D"))
    return pd.Series(sorted(rows))


def test_log_linear_poisson_recovers_the_effect_and_beats_homogeneous():
    rng = np.random.default_rng(3)
    months = pd.period_range("2010-01", "2021-12", freq="M")
    zv = np.sin(np.arange(len(months)) / 6) * 1.5
    z = pd.DataFrame({"stress": zv}, index=months)
    t = _nhpp(rng, months, zv)
    tr, te = t[t < "2019-01-01"], t[t >= "2019-01-01"]
    nh = LogLinearPoisson().fit(tr, "2010-01-01", "2019-01-01", z)
    ho = HomogeneousPoisson().fit(tr, "2010-01-01", "2019-01-01")
    assert nh.b[0] / z.loc[:"2018-12", "stress"].std(ddof=0) == pytest.approx(0.7, abs=0.1)
    d = nh.loglik_terms(te, "2019-01-01", "2022-01-01", z) - ho.loglik_terms(te, "2019-01-01", "2022-01-01")
    assert d.mean() > 0
    with pytest.raises(ValueError, match="as-of"):
        nh.loglik_terms(te, "2019-01-01", "2023-01-01", z)                   # no covariates for 2022


# ----------------------------------------------------------------------------- H4


def test_reweighting_recovers_the_uae_mix_when_the_assumption_holds():
    rng = np.random.default_rng(4)
    classes = ["CPBP", "EF", "IF", "EDPM"]
    p_type = {"bank": [0.2, 0.5, 0.2, 0.1], "exchange_house": [0.8, 0.05, 0.05, 0.1]}   # shared P(type | sector)
    us_s = rng.choice(["bank", "exchange_house"], 6000, p=[0.9, 0.1])
    ua_s = rng.choice(["bank", "exchange_house"], 300, p=[0.3, 0.7])
    draw = lambda s: [rng.choice(classes, p=p_type[x]) for x in s]           # noqa: E731
    us_y, ua_y = draw(us_s), draw(ua_s)
    rw = reweighted_mix(us_y, us_s, ua_s, classes)
    truth = 0.3 * np.array(p_type["bank"]) + 0.7 * np.array(p_type["exchange_house"])
    assert jsd(rw.mix, truth) < 0.01 < jsd(us_unweighted(us_y, classes), truth)
    assert 0 < rw.effective_sample_size < rw.n and not rw.capped_sectors
    assert stability_jsd(us_y, us_s, ua_y, ua_s, classes)["jsd"].max() < 0.05

    proto = H.open_protocol("synthetic")
    fast = H.Protocol(copy.deepcopy(proto.data), proto.sha256, "synthetic")
    fast.data["global"]["bootstrap"]["resamples"] = 1000
    res = H.decide_h4(fast, ua_y, {"reweighted": rw.mix, "uae_only": uae_only_mix(ua_y[:20], classes),
                                   "us_unweighted": us_unweighted(us_y, classes)}, classes)
    assert res.outcome == "supported"                                        # baselines plug into the harness


def test_reweighting_caps_extreme_weights():
    rw = reweighted_mix(["A"] * 999 + ["B"], ["big"] * 999 + ["rare"], ["rare"] * 50, ["A", "B"])
    assert rw.weights_by_sector["rare"] == 10.0 and rw.capped_sectors == ["rare"]
    assert uae_only_mix([], ["A", "B"]).tolist() == [0.5, 0.5]               # Laplace alpha = 1 with no data
