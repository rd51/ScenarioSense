"""H1 evaluation runner on synthetic gold rows with scripted predictors (no model, no network, no real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scenariosense.data.basel import BASEL_L1
from scenariosense.eval import h1
from scenariosense.eval import harness as H


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def noisy(acc: float, seed: int, seen: list | None = None, proba: bool = False, conf: bool = False):
    """A predictor right with probability `acc` (wrong answers are a fixed other class)."""
    def pred(proto, df):
        if seen is not None:
            seen.append(df.copy())
        rng = np.random.default_rng(seed)
        y = df["label"].tolist()
        labs = [c if rng.random() < acc else ("IF" if c != "IF" else "EF") for c in y]
        p = None
        if proba:
            p = np.full((len(labs), 7), 0.05)
            for i, c in enumerate(labs):
                p[i, list(BASEL_L1).index(c)] = 0.7
        return h1.Prediction(labs, p, [0.8] * len(labs) if conf else None)
    return pred


def systems(dl1_acc=0.95, base_acc=0.5, seen=None):
    return {"DL-1": noisy(dl1_acc, 1, proba=True), "TF-IDF+SVM": noisy(base_acc, 2), "ComplementNB": noisy(base_acc, 3),
            "LLM zero-shot": noisy(base_acc, 4, seen, conf=True), "LLM few-shot": noisy(base_acc, 5, conf=True)}


def test_llms_see_only_post_cutoff_events_and_the_primary_uses_that_subset(proto):
    test, seen = h1.simulate(240, seed=1), []
    out = h1.run(proto, test, systems(seen=seen))
    assert (seen[0]["action_date"] > pd.Timestamp(proto.llm_cutoff)).all()
    assert out["scope"]["n_post_cutoff"] == len(seen[0]) < out["scope"]["n_all"] == 240
    assert out["primary"]["details"]["n"] == out["scope"]["n_post_cutoff"]
    assert out["primary"]["details"]["test_set"] == "UAE gold, post-cutoff"
    assert out["primary"]["outcome"] == "supported"
    d = out["descriptive_full_set"]
    assert d["outcome"] == "descriptive_only" and d["details"]["n"] == 240
    assert set(d["systems"]) == {"DL-1", "TF-IDF+SVM", "ComplementNB"}


def test_a_close_race_is_not_supported_and_secondary_metrics_are_honest(proto):
    out = h1.run(proto, h1.simulate(240, seed=2), systems(dl1_acc=0.6, base_acc=0.6))
    assert out["primary"]["outcome"] == "not_supported"
    sec = out["secondary"]["post_cutoff"]
    assert sec["DL-1"]["from"] == "class probabilities" and sec["DL-1"]["ece"] is not None
    assert sec["LLM zero-shot"]["from"].startswith("stated confidence")
    assert sec["TF-IDF+SVM"]["ece"] is None and "not available" in sec["TF-IDF+SVM"]["from"]


def test_uninformative_uae_set_reports_the_fallback_as_not_runnable(proto):
    test = h1.simulate(120, seed=3, mix={"CPBP": 0.97, "EDPM": 0.03})
    out = h1.run(proto, test, systems())
    assert out["primary"]["outcome"] == "uninformative"
    assert out["fallback"]["status"] == "NOT RUNNABLE"


def test_guards(proto):
    test = h1.simulate(60, seed=4)
    with pytest.raises(ValueError, match="missing"):
        h1.run(proto, test, {k: v for k, v in systems().items() if k != "LLM few-shot"})
    with pytest.raises(H.ProtocolError):                          # real rows in synthetic mode
        h1.run(proto, test.assign(is_synthetic=False), systems())
    with pytest.raises(H.ProtocolError, match="weak"):
        h1.run(proto, test.assign(labels_source="weak_keyword_v1"), systems())
    short = systems()
    short["DL-1"] = lambda p, df: h1.Prediction(["CPBP"] * (len(df) - 1))
    with pytest.raises(ValueError, match="returned"):
        h1.run(proto, test, short)
    out = h1.run(proto, test, systems())
    with pytest.raises(H.ProtocolError, match="never saved"):
        h1.save(out)


def test_test_frame_uses_the_document_text_when_long_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(h1.paths, "ROOT", tmp_path)
    (tmp_path / "doc.txt").write_text("x" * 600, encoding="utf-8")
    gold = pd.DataFrame({"event_id": ["A", "B"], "regulator": "DFSA", "action_date": ["2025-01-05", "2020-02-01"],
                         "gold_basel_L1": ["CPBP", "EDPM"], "labels_source": "gold_two_annotator_v1"})
    queue = pd.DataFrame({"event_id": ["A", "B"], "description": ["fine for AML", "late filing"],
                          "document_text_file": ["doc.txt", ""]})
    events = pd.DataFrame({"event_id": ["A", "B"], "date_precision": ["day", "month"]})
    df = h1.test_frame(gold, queue, events)
    assert df["text"].tolist() == ["x" * 600, "late filing"] and df["label"].tolist() == ["CPBP", "EDPM"]
    assert df["date_precision"].tolist() == ["day", "month"] and not df["is_synthetic"].any()


def test_latest_dl1_run_refuses_smoke_runs(tmp_path):
    (tmp_path / "20261214-205544-smoke").mkdir()
    with pytest.raises(FileNotFoundError, match="smoke runs are never evaluated"):
        h1.latest_dl1_run(tmp_path)
