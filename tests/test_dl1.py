"""DL-1 (XLM-R classifier) on a tiny random XLM-R and a word-hash tokenizer: no download, seconds on CPU."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from scenariosense.models import dl1


class WordTok:
    """Stands in for the XLM-R tokenizer: one id per whitespace word, XLM-R pair layout <s> A </s></s> B </s>."""
    pad_token_id, cls_token_id, sep_token_id = 1, 0, 2

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [5 + sum(map(ord, w)) % 90 for w in str(text).split()]}


def tiny_factory():
    from transformers import XLMRobertaConfig, XLMRobertaModel

    cfg = XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=64, max_position_embeddings=80, pad_token_id=1)

    def make():
        torch.manual_seed(0)                     # "pretrained" = the same weights every call
        return XLMRobertaModel(cfg, add_pooling_layer=False)
    return make


@pytest.fixture
def cfg():
    c = dl1.load_config()
    c["input"].update(max_length=24, window_stride=4, max_windows=3)
    c["training"].update(lr=3e-3, batch_size=8, warmup_fraction=0.0, threads=2)
    return c


def toy(n_per=12, seed=0):
    """Two separable classes (fraud words vs system-failure words); P-COLD-like gold rows."""
    rng = np.random.default_rng(seed)
    fraud, outage = ["teller", "embezzled", "forged", "cash"], ["outage", "system", "failed", "server"]
    rows = []
    for k in range(n_per):
        for lab, words in (("IF", fraud), ("BDSF", outage)):
            rows.append({"item_id": f"T-{lab}-{k}", "text_a": "case", "label": lab, "regulator": "P-COLD",
                         "text_b": " ".join(rng.choice(words, 6)), "label_source": "pcold_gold(test)",
                         "split": "val" if k % 4 == 0 else "train"})
    return pd.DataFrame(rows)


def test_class_weights_follow_the_prereg_formula_and_cap():
    w = dl1.class_weights(["IF"] * 90 + ["EF"] * 9 + ["DPA"], ["IF", "EF", "DPA", "EPWS"], cap=10)
    # N = 100, K = 4: IF 100/(4*90); EF 100/(4*9); DPA 100/4 = 25 -> capped; EPWS absent -> cap
    assert w == pytest.approx([100 / 360, 100 / 36, 10, 10])


def test_training_refuses_weak_labels_uae_rows_and_unknown_codes():
    classes = dl1.load_config()["loss"]["classes"]
    ok = toy()
    dl1.check_training_rows(ok, classes)
    with pytest.raises(ValueError, match="non-gold"):
        dl1.check_training_rows(ok.assign(label_source="weak_keyword_v1"), classes)
    with pytest.raises(ValueError, match="UAE"):
        dl1.check_training_rows(ok.assign(regulator="FSRA"), classes)
    with pytest.raises(ValueError, match="unknown"):
        dl1.check_training_rows(ok.assign(label="FRAUD"), classes)


def test_windows_repeat_the_title_and_respect_the_limits():
    tok = WordTok()
    text = " ".join(f"w{i}" for i in range(60))
    w = dl1.windows(tok, "the title", text, max_length=24, stride=4, max_windows=3)
    assert len(w) == 3 and all(len(x) <= 24 for x in w)
    title = tok("the title")["input_ids"]
    assert all(x[1:1 + len(title)] == title for x in w)
    assert len(dl1.windows(tok, "t", "short text", 24, 4, 3)) == 1


def test_pair_layout_matches_the_real_xlmr_tokenizer():
    cfg = dl1.load_config()
    d = dl1.model_dir(cfg)
    if not all((d / f).exists() for f in cfg["model"]["files"]):
        pytest.skip("pinned XLM-R checkpoint not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    ours = dl1.windows(tok, "银行内部欺诈", "Teller embezzled cash.", 64, 8, 1)[0]
    assert ours == tok("银行内部欺诈", "Teller embezzled cash.")["input_ids"]


def test_select_epoch_ties_go_to_the_earlier_epoch():
    h = [{"epoch": 1, "val_macro_f1": 0.5}, {"epoch": 2, "val_macro_f1": 0.7}, {"epoch": 3, "val_macro_f1": 0.7}]
    assert dl1.select_epoch(h) == 2


def test_fit_learns_a_separable_task_keeps_embeddings_frozen_and_is_seeded(cfg):
    df = toy()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    m = dl1.DL1(tiny_factory(), WordTok(), cfg)
    before = m._new_net().encoder.embeddings.word_embeddings.weight.detach().clone()
    hist = m.fit(tr, epochs=14, val=va, progress=None)
    assert hist[-1]["val_macro_f1"] == 1.0 and hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert torch.equal(m.net.encoder.embeddings.word_embeddings.weight, before)
    p = m.predict_proba(va["text_a"], va["text_b"])
    assert p.shape == (len(va), 7) and np.allclose(p.sum(1), 1)
    assert m.predict(["case"], ["teller forged cash cash embezzled"]) == ["IF"]
    m2 = dl1.DL1(tiny_factory(), WordTok(), cfg)
    m2.fit(tr, epochs=14, val=va, progress=None)
    assert np.allclose(m2.predict_proba(va["text_a"], va["text_b"]), p, atol=1e-6)


def test_long_text_probabilities_are_the_mean_over_windows(cfg):
    m = dl1.DL1(tiny_factory(), WordTok(), cfg)
    m.fit(toy(4), epochs=1, progress=None)
    long = " ".join(["teller"] * 30 + ["outage"] * 30)
    wins = dl1.windows(m.tokenizer, "case", long, 24, 4, 3)
    assert len(wins) == 3
    m.net.eval()
    with torch.no_grad():
        per = [torch.softmax(m.net(*dl1._pad([w], 1)), -1).numpy()[0] for w in wins]
    assert np.allclose(m.predict_proba(["case"], [long])[0], np.mean(per, 0), atol=1e-6)


def test_save_load_round_trip_skips_frozen_embeddings_and_checks_the_hash(cfg, tmp_path):
    m = dl1.DL1(tiny_factory(), WordTok(), cfg)
    m.fit(toy(4), epochs=1, progress=None)
    out = m.save(tmp_path / "run", {"kind": "test"})
    from safetensors.torch import load_file

    assert not any(k.startswith("encoder.embeddings.word_embeddings.") for k in load_file(str(out / dl1.WEIGHTS)))
    back = dl1.DL1.load(out, tiny_factory(), WordTok(), cfg)
    x = (["case"], ["teller outage cash"])
    assert np.allclose(back.predict_proba(*x), m.predict_proba(*x), atol=1e-6)
    meta = json.loads((out / dl1.META).read_text(encoding="utf-8"))
    meta["weights_sha256"] = "0" * 64
    (out / dl1.META).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        dl1.DL1.load(out, tiny_factory(), WordTok(), cfg)


def test_run_training_selects_refits_and_records_provenance(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(dl1, "load_config", lambda: cfg)
    r = dl1.run_training(epochs=3, smoke=True, factory_and_tokenizer=(tiny_factory(), WordTok()),
                         artifacts_root=tmp_path, log_mlflow=False, frame=toy(), progress=None)
    meta = json.loads((tmp_path / r["run_dir"].split("\\")[-1].split("/")[-1] / dl1.META).read_text(encoding="utf-8"))
    assert r["kind"] == "smoke" and len(r["val_macro_f1_by_epoch"]) == 3
    assert meta["chosen_epoch"] == dl1.select_epoch(meta["selection_history"])
    assert len(meta["history"]) == meta["chosen_epoch"]            # the refit ran for the chosen number of epochs
    assert meta["train_rows"] == 18 and meta["val_rows"] == 6
    assert meta["dl1_config_sha256"] == dl1.config_sha256() and meta["model_revision"] == cfg["model"]["revision"]
    with pytest.raises(ValueError, match="smoke"):
        dl1.run_training(epochs=2, factory_and_tokenizer=(tiny_factory(), WordTok()), artifacts_root=tmp_path,
                         log_mlflow=False, frame=toy(), progress=None)


def test_config_pins_the_prereg_choices():
    c = dl1.load_config()
    assert c["model"]["id"] == "FacebookAI/xlm-roberta-base" and len(c["model"]["revision"]) == 40
    assert c["loss"]["cap"] == 10 and sorted(c["loss"]["classes"]) == sorted(
        ["IF", "EF", "EPWS", "CPBP", "DPA", "BDSF", "EDPM"])
    assert c["outputs"]["mlflow_stage_tag"] != "evaluation"


def test_gradient_accumulation_gives_the_same_step_as_one_batch(cfg, monkeypatch):
    """micro_batch_size only saves memory: with dropout off, 4 micro-batches of 2 == 1 batch of 8 (weighted mean)."""
    from transformers import XLMRobertaConfig, XLMRobertaModel

    monkeypatch.setattr(dl1.XLMRClassifier.__init__, "__defaults__", (0.0,))
    c = XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=80, pad_token_id=1,
                         hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)

    def make():
        torch.manual_seed(0)
        return XLMRobertaModel(c, add_pooling_layer=False)

    df = toy(4).assign(label=["IF", "BDSF", "IF", "EF"] * 2)     # unequal class weights inside one batch
    nets = []
    for micro in (8, 2):
        cfg["training"].update(batch_size=8, micro_batch_size=micro)
        m = dl1.DL1(make, WordTok(), cfg)
        m.fit(df, epochs=1, progress=None)
        nets.append(m.net.state_dict())
    for k in nets[0]:
        assert torch.allclose(nets[0][k], nets[1][k], atol=1e-5), k


# ----------------------------------------------------------------------------- long-run safety (config v1.3)


class Stop(Exception):
    pass


def _stop_after(n):
    seen = []

    def cb(msg):
        if '"epoch"' in msg:
            seen.append(msg)
            if len(seen) == n:
                raise Stop
    return cb


def test_an_interrupted_fit_resumes_to_the_same_result(cfg, tmp_path):
    df = toy()
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    ref = dl1.DL1(tiny_factory(), WordTok(), cfg)
    ref.fit(tr, 3, val=va, progress=None)
    ck, fp = tmp_path / "select.pt", {"phase": "select"}
    with pytest.raises(Stop):                                    # "crash" after epoch 1 (its checkpoint is saved)
        dl1.DL1(tiny_factory(), WordTok(), cfg).fit(tr, 3, val=va, progress=_stop_after(1), checkpoint=ck,
                                                    fingerprint=fp)
    msgs = []
    resumed = dl1.DL1(tiny_factory(), WordTok(), cfg)
    resumed.fit(tr, 3, val=va, progress=msgs.append, checkpoint=ck, fingerprint=fp)
    assert '"resumed_after_epoch": 1' in msgs[0]
    a, b = ref.net.state_dict(), resumed.net.state_dict()
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    strip = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]  # noqa: E731
    assert json.loads(json.dumps(strip(ref.history), default=float)) == strip(resumed.history)
    with pytest.raises(ValueError, match="different run"):       # same file, different data or settings
        dl1.DL1(tiny_factory(), WordTok(), cfg).fit(tr.iloc[:-1], 3, checkpoint=ck, fingerprint=fp, progress=None)


def test_run_training_checkpoints_then_cleans_up(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(dl1, "load_config", lambda: cfg)
    with pytest.raises(Stop):
        dl1.run_training(epochs=2, smoke=True, factory_and_tokenizer=(tiny_factory(), WordTok()),
                         artifacts_root=tmp_path, log_mlflow=False, frame=toy(), progress=_stop_after(1))
    assert len(list((tmp_path / "_checkpoints").glob("*/select.pt"))) == 1
    r = dl1.run_training(epochs=2, smoke=True, factory_and_tokenizer=(tiny_factory(), WordTok()),
                         artifacts_root=tmp_path, log_mlflow=False, frame=toy(), progress=None)
    assert r["kind"] == "smoke" and not list((tmp_path / "_checkpoints").glob("*/*.pt"))


def test_preflight_blocks_a_full_run_beside_another_heavy_job(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(dl1, "load_config", lambda: cfg)
    monkeypatch.setattr(dl1, "_other_heavy_jobs", lambda: ["pid 1: scenariosense translate pcold"])
    pre = dl1.preflight(cfg, tmp_path)
    assert not pre["ok"] and any("translate" in p for p in pre["problems"])
    with pytest.raises(RuntimeError, match="preflight failed"):
        dl1.run_training(factory_and_tokenizer=(tiny_factory(), WordTok()), artifacts_root=tmp_path,
                         log_mlflow=False, progress=None)
    monkeypatch.setattr(dl1, "_other_heavy_jobs", lambda: [])
    cfg["run"]["preflight"]["min_free_ram_gb"] = 0.0
    assert "translate" not in " ".join(dl1.preflight(cfg, tmp_path)["problems"])
