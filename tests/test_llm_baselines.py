"""LLM client, versioned prompts and the LLM baselines - with a scripted fake model (no network, no real data)."""

import datetime as dt
import json

import pandas as pd
import pytest

from scenariosense import llm_registry, prompts
from scenariosense.baselines import load_config
from scenariosense.baselines.llm_text import LLMClassifier
from scenariosense.baselines.single_llm import SingleLLMCard, parse_card, stability_views
from scenariosense.eval import harness as H
from scenariosense.eval.metrics import macro_f1, stability
from scenariosense.gcc.profile import load_profile
from scenariosense.llm import OllamaClient, ScriptedLLM, parse_json, require_allowed, write_calls_jsonl
from scenariosense.llm_registry import ModelCutoffError

KEYWORDS = {"stole": "IF", "hacker": "EF", "misled": "CPBP", "late filing": "EDPM"}


@pytest.fixture
def proto():
    return H.open_protocol("synthetic")


def _events(texts, date="2025-03-01", synthetic=True):
    return pd.DataFrame({"event_id": [f"S{i}" for i in range(len(texts))], "text": texts,
                         "action_date": pd.Timestamp(date), "date_precision": "day",
                         "is_synthetic": synthetic, "regulator": "SYN"})


def keyword_llm(messages, schema):
    """Reads only the LAST event block, so few-shot examples cannot leak into the answer."""
    target = messages[-1]["content"].rsplit('"""', 2)[-2].lower()
    lab = next((v for k, v in KEYWORDS.items() if k in target), "BDSF")
    return json.dumps({"label": lab, "confidence": 0.8})


# ----------------------------------------------------------------------------- prompts


def test_prompts_are_registered_hashed_and_render_strictly():
    reg = prompts.registry()
    for agent in ("h1_zero_shot", "h1_few_shot", "single_llm_card"):
        assert len(reg[agent]["v1"]) == 64
    p = prompts.load_prompt("h1_zero_shot", "v1")
    msgs = p.render(text="An employee stole funds.")
    assert [m["role"] for m in msgs] == ["system", "user"] and "stole" in msgs[1]["content"]
    assert "<!--" not in msgs[0]["content"] and "{{" not in msgs[1]["content"]
    with pytest.raises(ValueError, match="missing"):
        p.render()
    with pytest.raises(ValueError, match="unexpected"):
        p.render(text="x", extra="y")


def test_prompt_label_sets_match_basel_l1():
    from scenariosense.data.basel import BASEL_L1

    for agent in ("h1_zero_shot", "h1_few_shot"):
        sys_text = prompts.load_prompt(agent, "v1").render(
            **{k: "x" for k in prompts.load_prompt(agent, "v1").placeholders})[0]["content"]
        assert all(f"- {c} - {n}" in sys_text for c, n in BASEL_L1.items())


# ----------------------------------------------------------------------------- client and gates


def test_registry_gate_allows_the_preregistered_models_and_refuses_others(monkeypatch):
    require_allowed("llama3.1:8b")
    require_allowed("gemma3:4b")
    with pytest.raises(ModelCutoffError, match="unknown"):
        require_allowed("qwen2.5:7b")                       # no documented cutoff
    with pytest.raises(ModelCutoffError, match="not in config"):
        require_allowed("made-up:1b")
    monkeypatch.setattr(llm_registry, "prereg_cutoff", lambda: dt.date(2023, 6, 30))
    with pytest.raises(ModelCutoffError, match="pre-registered"):
        require_allowed("llama3.1:8b")                      # newer than the protocol's cutoff


def test_unreachable_server_is_recorded_not_raised():
    c = OllamaClient("llama3.1:8b", base_url="http://127.0.0.1:9", timeout_s=2)
    call = c.chat([{"role": "user", "content": "hi"}], call_tag="ping")
    assert call.error and "not reachable" in call.error and call.text == ""
    assert call.options["temperature"] == 0.0 and call.options["seed"] == 42


def test_parse_json_and_call_log(tmp_path):
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Sure! {"label": "IF"} done') == {"label": "IF"}
    assert parse_json("no json") is None and parse_json("[1, 2]") is None
    call = ScriptedLLM(lambda m, s: '{"x": 1}').chat([{"role": "user", "content": "q"}], call_tag="t")
    out = write_calls_jsonl(tmp_path / "calls.jsonl", [call, call])
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["messages_sha256"] == call.messages_sha256 and rows[0]["model"] == "scripted"


# ----------------------------------------------------------------------------- H1 LLM classifiers


TEST_TEXTS = ["A teller stole cash", "A hacker drained accounts", "The firm misled customers",
              "Repeated late filing of reports", "A teller stole client funds", "Customers were misled on fees"]
TEST_Y = ["IF", "EF", "CPBP", "EDPM", "IF", "CPBP"]


def test_zero_shot_runs_through_the_guard_and_records_calls(proto):
    pred = LLMClassifier(ScriptedLLM(keyword_llm)).predict(proto, _events(TEST_TEXTS))
    assert pred.labels == TEST_Y and macro_f1(TEST_Y, pred.labels) == 1.0
    assert len(pred.calls) == 6 and pred.prompt == "h1_zero_shot/v1" and pred.n_invalid == 0
    assert all(c.meta["prompt_sha256"] == pred.prompt_sha256 for c in pred.calls)


def test_llm_refuses_pre_cutoff_and_real_events(proto):
    clf = LLMClassifier(ScriptedLLM(keyword_llm))
    with pytest.raises(H.ProtocolError, match="LLM cutoff"):
        clf.predict(proto, _events(["x"], date="2024-08-31"))      # on the cutoff day: may be memorised
    with pytest.raises(H.ProtocolError, match="synthetic mode refuses real"):
        clf.predict(proto, _events(["x"], synthetic=False))
    with pytest.raises(H.ProtocolError, match="weak labels"):
        clf.predict(proto, _events(["x"]), labels_source=["weak_keyword_v1"])


def test_invalid_replies_are_scored_as_abstentions(proto):
    replies = iter(['{"label": "IF", "confidence": 0.9}', "I think internal fraud", '{"label": "Fraud"}', None])
    pred = LLMClassifier(ScriptedLLM(lambda m, s: next(replies))).predict(proto, _events(["a", "b", "c", "d"]))
    assert pred.labels == ["IF", "ABSTAIN", "ABSTAIN", "ABSTAIN"] and pred.n_invalid == 3
    assert pred.calls[3].error == "scripted failure"


def test_few_shot_draws_k_per_class_with_the_seed_and_refuses_leakage(proto):
    train = [f"case {i} stole" for i in range(12)] + [f"case {i} hacker" for i in range(3)]
    y = ["IF"] * 12 + ["EF"] * 3
    a = LLMClassifier(ScriptedLLM(keyword_llm), "few").fit(train, y)
    b = LLMClassifier(ScriptedLLM(keyword_llm), "few").fit(train, y)
    assert [e["train_row"] for e in a.examples] == [e["train_row"] for e in b.examples]       # seeded
    k = load_config()["H1"]["llm"]["k_per_class"]
    assert sum(e["label"] == "IF" for e in a.examples) == k and sum(e["label"] == "EF" for e in a.examples) == 3
    llm = ScriptedLLM(keyword_llm)
    pred = LLMClassifier(llm, "few").fit(train, y).predict(proto, _events(TEST_TEXTS))
    assert pred.labels == TEST_Y and "Labelled examples" in llm.seen[0][-1]["content"]
    with pytest.raises(H.ProtocolError, match="also appear in the test set"):
        a.predict(proto, _events([a.examples[0]["text"]]))
    with pytest.raises(ValueError, match="fit"):
        LLMClassifier(llm, "few").predict(proto, _events(["x"]))


def test_config_matches_prereg_llm_wording(proto):
    comps = " ".join(proto.data["hypotheses"]["H1"]["comparators"])
    assert "k=5 per class" in comps and load_config()["H1"]["llm"]["k_per_class"] == 5
    assert load_config()["H1"]["llm"]["options"]["temperature"] == 0.0


# ----------------------------------------------------------------------------- single-LLM card

GOOD = {"event_type": "CPBP", "failure_paths": ["AML screening missed sanctioned parties"],
        "control_gaps": ["no transaction monitoring"], "articles": ["7", "8.9", "42"],
        "severity_band_usd": {"low": 1e5, "high": 1e7}, "risk_rating": 4, "assumptions": ["mid-size bank"],
        "claims": [{"claim": "fines for AML are common", "source": "none"}]}


def test_card_parsing_validates_instead_of_trusting():
    index = load_profile("UAE").regulatory.article_index
    c = parse_card("E1", json.dumps(GOOD), index)
    assert c.articles == ["7", "8.9"] and c.invalid_articles == ["42"]          # 42 is not a C 1/2026 article
    assert c.band_mid == pytest.approx(1e6) and c.risk_rating == 4 and c.kind == "baseline_single_llm"
    v = c.view()
    assert v.event_type == "CPBP" and v.articles == frozenset({"7", "8.9"})
    bad = parse_card("E2", json.dumps({**GOOD, "severity_band_usd": {"low": 5, "high": 1}, "risk_rating": 9,
                                       "event_type": "Fraud"}), index)
    assert bad.band_mid is None and bad.risk_rating is None and bad.event_type is None and len(bad.problems) >= 3
    assert parse_card("E3", "not json", index).problems == ["unparseable reply"]


def test_single_llm_card_gets_the_article_index_but_no_precedents(proto):
    llm = ScriptedLLM(lambda m, s: json.dumps(GOOD))
    run = SingleLLMCard(llm).assess(proto, _events(["Bank fined for AML failures", "Exchange house breach"]))
    assert len(run.cards) == 2 and run.prompt == "single_llm_card/v1" and run.seed == 42
    system = llm.seen[0][0]["content"]
    assert "- 8 - ICT and Cybersecurity Management" in system and "United Arab Emirates" in system
    assert "precedent" not in llm.seen[0][1]["content"].lower()
    with pytest.raises(H.ProtocolError):
        SingleLLMCard(llm).assess(proto, _events(["old"], date="2020-01-01"))


def test_reruns_feed_the_stability_metric(proto):
    df = _events(["e1", "e2"])
    runs = []
    for seed in (42, 43, 44):
        rating = 4 if seed != 44 else 2
        llm = ScriptedLLM(lambda m, s, r=rating: json.dumps({**GOOD, "risk_rating": r}))
        runs.append(SingleLLMCard(llm).assess(proto, df, seed=seed))
    assert [r.calls[0].options["seed"] for r in runs] == [42, 43, 44]
    views = stability_views(runs)
    assert len(views) == 2 and stability(views[0]) == pytest.approx(1 - (0.25 * 0.5) * 2 / 3)
