"""DL-1: Basel L1 event-type classifier on XLM-R base (prereg H1; settings in config/dl1.yaml).

    p = softmax(W . XLM-R(x)_<s> + b)          L = -sum_c w_c y_c log p_c,   w_c = N / (K N_c), capped at 10

XLM-R reads P-COLD's Chinese directly - the cross-lingual transfer is the point of DL-1 - while the lexical
baselines must train on the pinned MT translation (translate-train). The UAE set (English) is the test set and is
refused as training data; weak keyword labels are refused too.

Model selection: best epoch by macro-F1 on the P-COLD validation split, then a refit on train + validation for that
many epochs (the lexical baselines also refit on train + validation). Only the parameters that training changes are
saved (the frozen word embeddings come back from the pinned checkpoint), with a meta.json that records the config
hash, model revision, data hashes, class weights and the full epoch history.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from .. import paths
from ..data.schema import UAE_REGULATORS
from ..eval.metrics import accuracy, expected_calibration_error, macro_f1, per_class_f1
from ..repro import seed_everything, sha256_file, sha256_text, sha256_text_file

CONFIG = paths.CONFIG_DIR / "dl1.yaml"
GOLD_SOURCES = ("pcold_gold", "gold_two_annotator")
TITLE_MAX_TOKENS = 64
N_SPECIAL_PAIR = 4                      # XLM-R pair: <s> A </s></s> B </s>
WEIGHTS = "weights.safetensors"
META = "meta.json"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def config_sha256() -> str:
    return sha256_text_file(CONFIG)


def model_dir(cfg: dict | None = None) -> Path:
    return paths.ROOT / (cfg or load_config())["model"]["local_dir"]


# ----------------------------------------------------------------------------- data


def class_weights(labels: Sequence[str], classes: Sequence[str], cap: float) -> np.ndarray:
    """w_c = N / (K * N_c), capped; a class absent from `labels` gets the cap (it never contributes to the loss)."""
    labels = list(labels)
    n, k = len(labels), len(classes)
    counts = {c: labels.count(c) for c in classes}
    return np.array([min(cap, n / (k * counts[c])) if counts[c] else cap for c in classes], dtype=np.float64)


def check_training_rows(df: pd.DataFrame, classes: Sequence[str]) -> None:
    """Refuse anything that must not train DL-1: weak / non-gold labels, UAE rows (the H1 test set), unknown codes."""
    src = df["label_source"].astype(str)
    weak = ~src.str.startswith(GOLD_SOURCES)
    if weak.any():
        raise ValueError(f"{int(weak.sum())} training row(s) have a non-gold label source "
                         f"({sorted(set(src[weak]))[:3]}): DL-1 trains on gold labels only (prereg H1)")
    uae = df["regulator"].astype(str).isin(UAE_REGULATORS)
    if uae.any():
        raise ValueError(f"{int(uae.sum())} UAE row(s) in the training data: UAE actions are the H1 test set")
    unknown = set(df["label"]) - set(classes)
    if unknown:
        raise ValueError(f"unknown Basel L1 label(s) {sorted(unknown)}")


def training_frame() -> tuple[pd.DataFrame, dict]:
    """P-COLD gold with its seeded 85/15 split. The US gold dev subset joins once it is annotated AND the team has
    fixed its year split (prereg also uses it as the H1 fallback test set) - until then it is reported absent."""
    p = pd.read_parquet(paths.PCOLD_PARQUET)
    df = pd.DataFrame({
        "item_id": "PCOLD-" + p["pcold_id"].astype(str), "text_a": p["title"].fillna("").astype(str),
        "text_b": p["text"].fillna("").astype(str), "label": p["basel_L1_label"], "split": p["split"],
        "label_source": p["basel_L1_label_source"], "regulator": "P-COLD", "language": p["language"]})
    info = {"pcold_rows": len(df), "pcold_sha256": sha256_file(paths.PCOLD_PARQUET),
            "us_dev_gold": "absent - not annotated yet; its year split must be fixed by the team before use"}
    return df, info


# ----------------------------------------------------------------------------- encoding


def windows(tokenizer, title: str, text: str, max_length: int, stride: int, max_windows: int) -> list[list[int]]:
    """Token-id windows for one (title, text) pair: the title (<= 64 tokens) is repeated in every window; the text
    is cut into overlapping slices that fill the rest of max_length. The first window is what training sees."""
    a = tokenizer(title, add_special_tokens=False)["input_ids"][:TITLE_MAX_TOKENS]
    b = tokenizer(text, add_special_tokens=False)["input_ids"]
    budget = max_length - len(a) - N_SPECIAL_PAIR
    if budget <= 0:
        raise ValueError("max_length too small for the title")
    step = max(1, budget - stride)
    starts = list(range(0, max(1, len(b) - stride), step)) if len(b) > budget else [0]
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id        # XLM-R pair: <s> A </s></s> B </s>
    return [[cls, *a, sep, sep, *b[s:s + budget], sep] for s in starts[:max_windows]]


def _pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids, mask


# ----------------------------------------------------------------------------- model


class XLMRClassifier(nn.Module):
    """softmax(W . h_<s> + b) on top of an XLM-R encoder (returns logits; softmax is applied in predict)."""

    def __init__(self, encoder: nn.Module, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(encoder.config.hidden_size, n_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.out(self.dropout(h))


def frozen_prefixes(freeze_embeddings: bool) -> tuple[str, ...]:
    return ("encoder.embeddings.word_embeddings.",) if freeze_embeddings else ()


def select_epoch(history: list[dict]) -> int:
    """Best validation macro-F1; ties -> the earlier epoch. Epochs are 1-based."""
    best = max(h["val_macro_f1"] for h in history)
    return min(h["epoch"] for h in history if h["val_macro_f1"] == best)


@dataclass
class DL1:
    """A fitted (or fitting) DL-1. `encoder_factory()` must return a fresh pretrained encoder each call."""
    encoder_factory: Callable[[], nn.Module]
    tokenizer: object
    cfg: dict
    classes: list[str] = field(default_factory=list)
    net: XLMRClassifier | None = None
    class_weights: list[float] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.classes = self.classes or list(self.cfg["loss"]["classes"])

    # --- encoding
    def _first_windows(self, a: Sequence[str], b: Sequence[str]) -> list[list[int]]:
        i = self.cfg["input"]
        return [windows(self.tokenizer, x, y, i["max_length"], i["window_stride"], 1)[0] for x, y in zip(a, b)]

    # --- training
    def _new_net(self) -> XLMRClassifier:
        net = XLMRClassifier(self.encoder_factory(), len(self.classes))
        for name, p in net.named_parameters():
            if name.startswith(frozen_prefixes(self.cfg["training"]["freeze_embeddings"])):
                p.requires_grad_(False)
        return net

    def fit(self, train: pd.DataFrame, epochs: int, val: pd.DataFrame | None = None,
            progress: Callable[[str], None] | None = None, checkpoint: Path | None = None,
            fingerprint: dict | None = None) -> list[dict]:
        """Fit a fresh network for `epochs` epochs; with `val`, record validation metrics after every epoch.
        With `checkpoint`, the full training state is saved after every epoch, and a matching checkpoint (same
        `fingerprint`) is resumed from its last completed epoch - the result equals an uninterrupted fit."""
        t = self.cfg["training"]
        seed = seed_everything(self.cfg["seed"])
        torch.use_deterministic_algorithms(True, warn_only=True)
        if t.get("threads"):
            torch.set_num_threads(int(t["threads"]))
        check_training_rows(train, self.classes)
        self.net = self._new_net()
        w = class_weights(train["label"], self.classes, self.cfg["loss"]["cap"])
        self.class_weights = [round(float(x), 6) for x in w]
        wt = torch.tensor(w, dtype=torch.float32)
        loss_sum = nn.CrossEntropyLoss(weight=wt, reduction="sum")        # sum_i w_{y_i} * nll_i
        seqs = self._first_windows(train["text_a"], train["text_b"])
        y = torch.tensor([self.classes.index(c) for c in train["label"]], dtype=torch.long)
        params = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
        bs = t["batch_size"]
        mb = int(t.get("micro_batch_size") or bs)
        steps = epochs * math.ceil(len(seqs) / bs)
        warm = int(t["warmup_fraction"] * steps)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        gen = torch.Generator().manual_seed(seed)
        pad = self.tokenizer.pad_token_id
        self.history = []
        start = 1
        fp = json.dumps({**(fingerprint or {}), "epochs": epochs, "n_train": len(train)}, sort_keys=True)
        if checkpoint is not None and Path(checkpoint).exists():
            ck = torch.load(checkpoint, weights_only=True)
            if ck["fingerprint"] != fp:
                raise ValueError(f"{checkpoint} belongs to a different run (config, data, phase or epochs differ); "
                                 "delete it to start this run fresh")
            missing, unexpected = self.net.load_state_dict(ck["trainable"], strict=False)
            if unexpected or [k for k in missing if self._trainable(k)]:
                raise ValueError(f"{checkpoint} does not fit the network")
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            gen.set_state(ck["gen"])
            torch.set_rng_state(ck["torch_rng"])
            self.history = json.loads(ck["history"])
            start = int(ck["epoch"]) + 1
            if progress:
                progress(json.dumps({"resumed_after_epoch": start - 1, "checkpoint": str(checkpoint)}))
        for ep in range(start, epochs + 1):
            self.net.train()
            order = torch.randperm(len(seqs), generator=gen).tolist()
            total, t0 = 0.0, time.time()
            for k in range(0, len(order), bs):
                idx = order[k:k + bs]
                denom = float(wt[y[idx]].sum())                  # weighted mean over the WHOLE batch, as one pass
                opt.zero_grad()
                batch_loss = 0.0
                for j in range(0, len(idx), mb):                 # gradient accumulation: same gradient, less memory
                    sub = idx[j:j + mb]
                    ids, mask = _pad([seqs[i] for i in sub], pad)
                    part = loss_sum(self.net(ids, mask), y[sub]) / denom
                    part.backward()
                    batch_loss += float(part.detach())
                nn.utils.clip_grad_norm_(params, t["grad_clip_norm"])
                opt.step()
                sched.step()
                total += batch_loss * len(idx)
            h = {"epoch": ep, "train_loss": total / len(seqs), "seconds": round(time.time() - t0, 1)}
            if val is not None and len(val):
                h.update(self.score(val))
            self.history.append(h)
            if checkpoint is not None:
                self._save_checkpoint(Path(checkpoint), fp, ep, opt, sched, gen)
            if progress:
                progress(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()
                                     if not isinstance(v, dict)}))
        return self.history

    def _trainable(self, name: str) -> bool:
        return not name.startswith(frozen_prefixes(self.cfg["training"]["freeze_embeddings"]))

    def _save_checkpoint(self, path: Path, fp: str, epoch: int, opt, sched, gen) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"fingerprint": fp, "epoch": epoch,
                 "trainable": {k: v for k, v in self.net.state_dict().items() if self._trainable(k)},
                 "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(),
                 "torch_rng": torch.get_rng_state(), "history": json.dumps(self.history, default=float)}
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)                            # atomic: a crash mid-write leaves the previous epoch intact

    # --- prediction
    @torch.no_grad()
    def predict_proba(self, titles: Sequence[str], texts: Sequence[str], batch_size: int = 8) -> np.ndarray:
        """(n, K) probabilities in `self.classes` order; long texts are read in windows and averaged."""
        if self.net is None:
            raise RuntimeError("DL-1 is not fitted")
        i = self.cfg["input"]
        self.net.eval()
        flat, owner = [], []
        for n, (a, b) in enumerate(zip(titles, texts)):
            for wdw in windows(self.tokenizer, str(a), str(b), i["max_length"], i["window_stride"], i["max_windows"]):
                flat.append(wdw)
                owner.append(n)
        probs = []
        for k in range(0, len(flat), batch_size):
            ids, mask = _pad(flat[k:k + batch_size], self.tokenizer.pad_token_id)
            probs.append(torch.softmax(self.net(ids, mask), dim=-1).numpy())
        p = np.concatenate(probs) if probs else np.zeros((0, len(self.classes)))
        owner = np.array(owner)
        return np.stack([p[owner == n].mean(0) for n in range(len(titles))])

    def predict(self, titles: Sequence[str], texts: Sequence[str]) -> list[str]:
        return [self.classes[j] for j in self.predict_proba(titles, texts).argmax(1)]

    def score(self, df: pd.DataFrame) -> dict:
        """Validation metrics on a labelled frame: macro-F1 over the classes present in it, per-class F1, accuracy,
        ECE. (Model selection only - the H1 test goes through the pre-registered harness.)"""
        p = self.predict_proba(df["text_a"], df["text_b"])
        pred = [self.classes[j] for j in p.argmax(1)]
        y = list(df["label"])
        return {"val_macro_f1": macro_f1(y, pred, labels=sorted(set(y))), "val_accuracy": accuracy(y, pred),
                "val_ece": expected_calibration_error(p, [self.classes.index(c) for c in y]),
                "val_per_class_f1": per_class_f1(y, pred)}

    # --- persistence
    def save(self, out_dir: Path, meta: dict) -> Path:
        from safetensors.torch import save_file

        out_dir.mkdir(parents=True, exist_ok=False)
        skip = frozen_prefixes(self.cfg["training"]["freeze_embeddings"])
        state = {k: v.contiguous() for k, v in self.net.state_dict().items() if not k.startswith(skip)}
        save_file(state, str(out_dir / WEIGHTS))
        meta = {**meta, "classes": self.classes, "class_weights": self.class_weights, "history": self.history,
                "frozen_not_saved": list(skip), "weights_sha256": sha256_file(out_dir / WEIGHTS)}
        (out_dir / META).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, run_dir: Path, encoder_factory: Callable[[], nn.Module], tokenizer, cfg: dict) -> "DL1":
        from safetensors.torch import load_file

        meta = json.loads((run_dir / META).read_text(encoding="utf-8"))
        if sha256_file(run_dir / WEIGHTS) != meta["weights_sha256"]:
            raise ValueError(f"{run_dir / WEIGHTS} does not match the hash in meta.json")
        m = cls(encoder_factory, tokenizer, cfg, classes=meta["classes"])
        m.net = m._new_net()
        missing, unexpected = m.net.load_state_dict(load_file(str(run_dir / WEIGHTS)), strict=False)
        bad = [k for k in missing if not k.startswith(tuple(meta["frozen_not_saved"]))]
        if bad or unexpected:
            raise ValueError(f"weights do not fit the network: missing {bad[:3]}, unexpected {unexpected[:3]}")
        m.class_weights, m.history = meta["class_weights"], meta["history"]
        return m


# ----------------------------------------------------------------------------- pinned checkpoint


def download(cfg: dict | None = None) -> Path:
    from huggingface_hub import snapshot_download

    cfg = cfg or load_config()
    m = cfg["model"]
    return Path(snapshot_download(m["id"], revision=m["revision"], allow_patterns=m["files"],
                                  local_dir=str(model_dir(cfg))))


def pretrained(cfg: dict | None = None) -> tuple[Callable[[], nn.Module], object]:
    """(encoder_factory, tokenizer) from the pinned local checkpoint; never reaches the network."""
    from transformers import AutoTokenizer, XLMRobertaModel

    cfg = cfg or load_config()
    d = model_dir(cfg)
    missing = [f for f in cfg["model"]["files"] if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"XLM-R checkpoint incomplete in {d} (missing {missing}) - run "
                                "`python -m scenariosense dl1 download`")
    tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    return (lambda: XLMRobertaModel.from_pretrained(str(d), local_files_only=True, add_pooling_layer=False)), tok


# ----------------------------------------------------------------------------- training run


def _subset(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A seeded slice that keeps every class present when it can (smoke runs only)."""
    if n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    first = df.groupby("label", group_keys=False).apply(lambda g: g.iloc[[rng.integers(len(g))]])
    rest = df.drop(first.index)
    take = rest.iloc[rng.permutation(len(rest))[:max(0, n - len(first))]]
    return pd.concat([first, take]).iloc[:n]


HEAVY_JOBS = ("translate", "dl1 train", "rag build", "collect ")


def _other_heavy_jobs() -> list[str]:
    """Other running `scenariosense` commands that load a model or a large file (this process and its parents
    excluded)."""
    import psutil

    me = psutil.Process()
    skip = {me.pid} | {p.pid for p in me.parents()}
    found = {}                                           # pid -> (ppid, command); Python interpreters only
    for p in psutil.process_iter(["pid", "ppid", "name", "cmdline"]):
        try:
            name, cmd = str(p.info["name"] or "").lower(), " ".join(p.info["cmdline"] or [])
        except (psutil.Error, TypeError):
            continue
        if (name.startswith("python") and p.info["pid"] not in skip and "-m scenariosense" in cmd
                and any(j in cmd for j in HEAVY_JOBS)):
            found[p.info["pid"]] = (p.info["ppid"], cmd[cmd.find("scenariosense"):][:80])
    # a Windows venv python.exe is a launcher whose child is the real interpreter: count each job once
    return [f"pid {pid}: {cmd}" for pid, (ppid, cmd) in found.items() if ppid not in found]


def _smoke_seconds_per_item(root: Path) -> float | None:
    """Training seconds per item from the latest smoke run (its first epoch also scored a validation slice)."""
    rates = []
    for m in sorted(root.glob("*-smoke/" + META)):
        meta = json.loads(m.read_text(encoding="utf-8"))
        h = meta.get("selection_history") or []
        if h and meta.get("train_rows"):
            rates.append(h[0]["seconds"] / (meta["train_rows"] + meta.get("val_rows", 0) / 4))
    return rates[-1] if rates else None


def preflight(cfg: dict | None = None, artifacts_root: Path | None = None) -> dict:
    """Is the machine ready for a full run? Checks the pinned checkpoint, the training data, free RAM and that no
    other heavy job is running; estimates the wall time from the latest smoke run."""
    cfg = cfg or load_config()
    pf = cfg["run"]["preflight"]
    root = artifacts_root or paths.ROOT / cfg["outputs"]["artifacts_dir"]
    problems, notes = [], []
    d = model_dir(cfg)
    if not all((d / f).exists() for f in cfg["model"]["files"]):
        problems.append(f"pinned checkpoint incomplete in {d} - run `dl1 download`")
    n_tr = n_va = 0
    if paths.PCOLD_PARQUET.exists():
        sp = pd.read_parquet(paths.PCOLD_PARQUET, columns=["split"])["split"].value_counts()
        n_tr, n_va = int(sp.get("train", 0)), int(sp.get("val", 0))
    else:
        problems.append(f"{paths.PCOLD_PARQUET} missing - run `pcold`")
    try:
        import psutil

        free = psutil.virtual_memory().available / 2**30
        others = _other_heavy_jobs()
    except ImportError:
        free, others = None, []
        notes.append("psutil not installed: free RAM and other jobs not checked")
    if free is not None and free < pf["min_free_ram_gb"]:
        problems.append(f"{free:.1f} GB RAM free < {pf['min_free_ram_gb']} GB")
    if pf.get("alone") and others:
        problems.append("other heavy jobs running: " + "; ".join(others))
    rate = _smoke_seconds_per_item(root)
    ep = cfg["training"]["epochs"]
    est = None if rate is None else round(rate * (ep * (n_tr + n_va / 4) + ep * (n_tr + n_va)) / 3600, 1)
    ckd = root / "_checkpoints"
    ck = sorted(str(p) for p in ckd.glob("*/*.pt")) if ckd.exists() else []
    return {"ok": not problems, "problems": problems, "notes": notes,
            "free_ram_gb": None if free is None else round(free, 1), "min_free_ram_gb": pf["min_free_ram_gb"],
            "train_rows": n_tr, "val_rows": n_va, "config_sha256": config_sha256(),
            "estimated_hours_upper": est,
            "estimate_basis": (f"latest smoke run's seconds per item; {ep} selection epochs + a refit of at most {ep}"
                               if est is not None else "no smoke run to estimate from"),
            "resumable_checkpoints": ck}


def run_training(limit: int | None = None, epochs: int | None = None, smoke: bool = False,
                 factory_and_tokenizer: tuple | None = None, artifacts_root: Path | None = None,
                 log_mlflow: bool = True, frame: pd.DataFrame | None = None,
                 progress: Callable[[str], None] | None = print, force: bool = False) -> dict:
    """Selection fit (train -> validation history -> best epoch), then the refit on train + validation, saved under
    artifacts/dl1/<run>. `smoke`/`limit` runs are tagged as such and must never be reported as DL-1 results.
    Every epoch is checkpointed; re-running the same command resumes. A full run needs `preflight` to pass
    (`force` overrides it and is recorded)."""
    cfg = load_config()
    seed = cfg["seed"]
    if epochs and not (smoke or limit):
        raise ValueError("--epochs overrides config/dl1.yaml: allowed only for smoke runs (--smoke or --limit)")
    tag = "smoke" if (smoke or limit) else "full"
    root = artifacts_root or paths.ROOT / cfg["outputs"]["artifacts_dir"]
    pre = None
    if tag == "full" and frame is None:
        pre = preflight(cfg, root)
        if not pre["ok"] and not force:
            raise RuntimeError("DL-1 preflight failed: " + "; ".join(pre["problems"]) +
                               " (wait for the other job to finish, or pass --force)")
    df, info = (frame, {"frame": "supplied"}) if frame is not None else training_frame()
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    if limit:
        tr, va = _subset(tr, limit, seed), _subset(va, max(7, limit // 4), seed)
    n_ep = epochs or cfg["training"]["epochs"]
    factory, tok = factory_and_tokenizer or pretrained(cfg)
    fp = {"kind": tag, "dl1_config_sha256": config_sha256(), "model_revision": cfg["model"]["revision"],
          "train_sha256": sha256_text("\n".join(tr["item_id"])), "val_sha256": sha256_text("\n".join(va["item_id"]))}
    ck_dir = None
    if cfg.get("run", {}).get("checkpoint_every_epoch"):
        ck_dir = root / "_checkpoints" / sha256_text(json.dumps(fp, sort_keys=True))[:16]
    t0 = time.time()
    m = DL1(factory, tok, cfg)
    hist = m.fit(tr, n_ep, val=va, progress=progress, checkpoint=ck_dir and ck_dir / "select.pt",
                 fingerprint={**fp, "phase": "select"})
    best = select_epoch(hist)
    final = DL1(factory, tok, cfg)
    if cfg["selection"]["refit_on_train_plus_val"]:
        final.fit(pd.concat([tr, va]), best, progress=progress, checkpoint=ck_dir and ck_dir / "refit.pt",
                  fingerprint={**fp, "phase": "refit"})                 # final.history = the refit's epochs
    else:
        final = m
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = root / f"{stamp}-{tag}"
    meta = {"run": out.name, "kind": tag, "dl1_config_sha256": config_sha256(), "model_id": cfg["model"]["id"],
            "model_revision": cfg["model"]["revision"], "seed": seed, "data": info,
            "train_rows": len(tr), "val_rows": len(va), "train_sha256": sha256_text("\n".join(tr["item_id"])),
            "val_sha256": sha256_text("\n".join(va["item_id"])), "epochs_run": n_ep, "chosen_epoch": best,
            "selection_history": hist, "wall_seconds": round(time.time() - t0, 1),
            "torch": torch.__version__, "threads": torch.get_num_threads(),
            "preflight": pre, "preflight_forced": bool(force and pre is not None and not pre["ok"]),
            "wall_seconds_note": "this process only; a resumed run's earlier epochs are in the histories' seconds"}
    final.save(out, meta)
    if ck_dir is not None and ck_dir.exists():
        import shutil

        shutil.rmtree(ck_dir)                            # the run is saved; its checkpoints are no longer needed
    result = {"run_dir": str(out), "kind": tag, "chosen_epoch": best,
              "val_macro_f1_by_epoch": [round(h["val_macro_f1"], 4) for h in hist],
              "val_ece_at_chosen": round(hist[best - 1]["val_ece"], 4), "wall_seconds": meta["wall_seconds"]}
    if log_mlflow:
        _log_mlflow(cfg, meta, hist, out)
    return result


def _log_mlflow(cfg: dict, meta: dict, hist: list[dict], out: Path) -> None:
    from ..repro import mlflow_setup

    mlflow = mlflow_setup(cfg["outputs"]["mlflow_experiment"])
    try:
        from ..eval.prereg import verify

        psha = verify()["sha256_actual"]
    except Exception:                                   # noqa: BLE001 - the tag is informative, not a gate
        psha = "unavailable"
    with mlflow.start_run(run_name=f"dl1-{meta['run']}"):
        mlflow.set_tags({"ss.stage": cfg["outputs"]["mlflow_stage_tag"], "ss.model": "DL-1", "ss.kind": meta["kind"],
                         "dl1_config_sha256": meta["dl1_config_sha256"], "prereg_sha256": psha,
                         "model_revision": meta["model_revision"]})
        mlflow.log_params({"lr": cfg["training"]["lr"], "batch_size": cfg["training"]["batch_size"],
                           "epochs": meta["epochs_run"], "max_length": cfg["input"]["max_length"],
                           "freeze_embeddings": cfg["training"]["freeze_embeddings"], "seed": meta["seed"],
                           "train_rows": meta["train_rows"], "val_rows": meta["val_rows"],
                           "chosen_epoch": meta["chosen_epoch"]})
        for h in hist:
            mlflow.log_metrics({k: v for k, v in h.items() if isinstance(v, float)}, step=h["epoch"])
        mlflow.log_artifact(str(out / META))
