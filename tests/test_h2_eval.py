"""H2 evaluation runner on dl2.simulate's known conditional tail (synthetic rows; small model settings for speed)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from scenariosense.baselines import tail
from scenariosense.eval import h2
from scenariosense.eval import harness as H
from scenariosense.eval import prereg
from scenariosense.models import dl2


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


@pytest.fixture
def fast(monkeypatch):
    """Small DL-2 and gbex settings so a fold fits in seconds (the runner logic is what is tested here)."""
    cfg = copy.deepcopy(dl2.load_config())
    cfg["training"].update(max_epochs=150, patience=30, ensemble_seeds=[42])
    base = copy.deepcopy(tail.load_config())
    base["H2"]["gbex"].update(max_trees=20, cv_folds=2)
    monkeypatch.setattr(tail, "load_config", lambda: base)
    return h2.default_factories(cfg)


def frame(n=4000, seed=0):
    f = h2.simulate(n, seed)
    rng = np.random.default_rng(9)
    f["entity"] = [f"Bank {k}" for k in rng.integers(0, 20000, len(f))]     # few repeat institutions
    return f


def test_folds_models_and_sensitivity(proto, fast):
    out = h2.run(proto, frame(), fast, origins=[2001, 2006, 2009])
    p = out["primary"]
    status = {f["fold"]: f["status"] for f in p["details"]["folds"]}
    assert status == {"2001": "insufficient tail data", "2006": "used", "2009": "used"}
    assert p["details"]["insufficient_tail_data_folds"] == ["2001"]
    assert sorted(p["details"]["folds_used"]) == ["2006", "2009"]
    assert set(p["details"]["pinball_0.99"]) == {"DL-2", "unconditional GPD", "GAM-GPD", "gbex"}
    assert p["outcome"] in ("supported", "not_supported") and p["details"]["threshold_quantile"] == 0.9
    assert set(out["sensitivity"]) == {"0.85", "0.95"}
    assert all(v["outcome"].startswith("sensitivity_only") for v in out["sensitivity"].values())
    used = [f for f in p["details"]["folds"] if f["status"] == "used"]
    assert all(f["removed_by_grouping"] >= 0 for f in used)


def test_comparators_get_dl2s_missing_value_rule():
    tr = pd.DataFrame({"VIXCLS": [10.0, np.nan, 30.0], "regulator": "A"})
    te = pd.DataFrame({"VIXCLS": [np.nan, 25.0], "regulator": "A"})
    a, b = h2.comparator_design(tr, te, ["VIXCLS"])
    assert a["VIXCLS"].tolist() == [10.0, 20.0, 30.0] and b["VIXCLS"].tolist() == [20.0, 25.0]   # train median
    assert a["VIXCLS_missing"].tolist() == ["present", "missing", "present"]
    assert b["VIXCLS_missing"].tolist() == ["missing", "present"]


def test_a_failed_fit_is_reported_and_its_fold_leaves_the_comparison(proto, fast):
    def boom(q):
        raise RuntimeError("did not converge")
    bad = {**fast, "gbex": boom}
    r = h2.evaluate(proto, frame(), 0.9, bad, origins=[2006, 2009])
    assert r["outcome"] == "not_testable"                                    # every fold failed: nothing to compare
    assert {f["status"] for f in r["folds"]} == {"failed"}
    assert [f["fold"] for f in r["failed_folds"]] == ["2006", "2009"]
    assert "did not converge" in r["failed_folds"][0]["error"]


def test_guards(proto, fast):
    f = frame(1500)
    with pytest.raises(ValueError, match="exactly"):
        h2.evaluate(proto, f, 0.9, {k: v for k, v in fast.items() if k != "gbex"})
    with pytest.raises(H.ProtocolError, match="L3"):
        h2.evaluate(proto, f.assign(regulator="DFSA"), 0.9, fast)
    real = H.Protocol(prereg.load(), "test-sha", "real")                       # stands in for an approved protocol
    with pytest.raises(H.ProtocolError, match="DL-1 predictions"):
        h2.evaluate(real, f.assign(is_synthetic=False, basel_L1_dl1=None), 0.9, fast)
    with pytest.raises(H.ProtocolError, match="never saved"):
        h2.save({"mode": "synthetic"})
