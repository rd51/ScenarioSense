"""P-COLD zh->en machine translation for H1 translate-train (prereg H1 `mt_model`, v1.5).

    python -m scenariosense translate pcold            -> data/processed/pcold_translated.parquet
                                                          reports/mt_spotcheck.md (20 bilingual pairs, seed 42)

Pinned model: Helsinki-NLP/opus-mt-zh-en at a fixed Hugging Face revision, downloaded once to
data/external/mt/ (git-ignored weights). Title and text are translated separately, split into sentences at Chinese
end punctuation (long sentences further at commas), beam search 4. Progress is cached per item in a JSONL file
keyed by the source hash, so an interrupted run resumes and a changed source text is re-translated.
Translations are TRAINING inputs only; they never become labels.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd

from .. import paths
from ..logging_utils import get_logger

log = get_logger("data.translate")

MT_MODEL = "Helsinki-NLP/opus-mt-zh-en"
MT_REVISION = "cf109095479db38d6df799875e34039d4938aaa6"
MT_FILES = ["config.json", "generation_config.json", "pytorch_model.bin", "source.spm", "target.spm",
            "tokenizer_config.json", "vocab.json", "README.md"]
MODEL_DIR = paths.ROOT / "data" / "external" / "mt" / f"opus-mt-zh-en@{MT_REVISION[:8]}"
CACHE = paths.PROCESSED_DIR / "pcold_translation_cache.jsonl"
OUT = paths.PROCESSED_DIR / "pcold_translated.parquet"
SPOTCHECK = paths.ROOT / "reports" / "mt_spotcheck.md"
NUM_BEAMS, MAX_TOKENS, BATCH, MAX_SEGMENT_CHARS = 4, 512, 16, 180

_END = re.compile(r"(?<=[。！？；!?;])")
_COMMA = re.compile(r"(?<=[，,、])")


def segments(text: str) -> list[str]:
    """Sentences at Chinese end punctuation; a sentence longer than MAX_SEGMENT_CHARS is split again at commas."""
    out: list[str] = []
    for sent in (s.strip() for s in _END.split(str(text or ""))):
        if not sent:
            continue
        if len(sent) <= MAX_SEGMENT_CHARS:
            out.append(sent)
            continue
        buf = ""
        for part in _COMMA.split(sent):
            if buf and len(buf) + len(part) > MAX_SEGMENT_CHARS:
                out.append(buf)
                buf = ""
            buf += part
        if buf:
            out.append(buf)
    return out


def source_hash(title: str, text: str) -> str:
    return hashlib.sha256(f"{title}\n\n{text}".encode("utf-8")).hexdigest()[:16]


def download_model() -> str:
    from huggingface_hub import snapshot_download

    if not (MODEL_DIR / "pytorch_model.bin").exists():
        log.info("downloading %s@%s -> %s", MT_MODEL, MT_REVISION[:8], MODEL_DIR)
        snapshot_download(MT_MODEL, revision=MT_REVISION, local_dir=str(MODEL_DIR), allow_patterns=MT_FILES)
    return str(MODEL_DIR)


class Translator:
    def __init__(self):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        torch.manual_seed(42)
        torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2) - 1))
        d = download_model()
        self.tok = MarianTokenizer.from_pretrained(d)
        self.model = MarianMTModel.from_pretrained(d).eval()
        self._torch = torch

    def __call__(self, segs: list[str]) -> list[str]:
        out = []
        for i in range(0, len(segs), BATCH):
            batch = segs[i:i + BATCH]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
            with self._torch.no_grad():
                gen = self.model.generate(**enc, num_beams=NUM_BEAMS)   # max_length 512 from the pinned generation_config
            out += self.tok.batch_decode(gen, skip_special_tokens=True)
        return out

    def text(self, t: str) -> str:
        segs = segments(t)
        return " ".join(self(segs)) if segs else ""


def _load_cache() -> dict[str, dict]:
    if not CACHE.exists():
        return {}
    rows = [json.loads(x) for x in CACHE.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["source_hash"]: r for r in rows if r.get("mt_revision") == MT_REVISION}


def translate_pcold(limit: int | None = None, translator=None) -> dict:
    src = pd.read_parquet(paths.PROCESSED_DIR / "pcold_train.parquet")
    src["source_hash"] = [source_hash(a, b) for a, b in zip(src["title"], src["text"])]
    cache = _load_cache()
    todo = src[~src["source_hash"].isin(cache)]
    if limit is not None:
        todo = todo.head(limit)
    tr = translator
    if len(todo) and tr is None:
        tr = Translator()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a", encoding="utf-8") as f:
        for k, (_, r) in enumerate(todo.iterrows(), 1):
            rec = {"source_hash": r["source_hash"], "pcold_id": r["pcold_id"], "title_en": tr.text(r["title"]),
                   "text_en": tr.text(r["text"]), "mt_model": MT_MODEL, "mt_revision": MT_REVISION,
                   "n_segments": len(segments(r["title"])) + len(segments(r["text"]))}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cache[r["source_hash"]] = rec
            if k % 50 == 0:
                log.info("translated %d / %d", k, len(todo))
    done = src[src["source_hash"].isin(cache)].copy()
    for c in ("title_en", "text_en", "mt_model", "mt_revision"):
        done[c] = [cache[h][c] for h in done["source_hash"]]
    out = {"items": len(src), "translated": len(done), "newly_translated": len(todo),
           "remaining": len(src) - len(done), "mt_model": MT_MODEL, "mt_revision": MT_REVISION}
    if len(done) == len(src):
        done.to_parquet(OUT, index=False)
        out["file"] = str(OUT.relative_to(paths.ROOT))
        out["spotcheck"] = write_spotcheck(done)
    return out


def write_spotcheck(df: pd.DataFrame, n: int = 20) -> str:
    """20 seeded bilingual pairs for a human reader (the prereg's reported spot check)."""
    rng = np.random.default_rng(42)
    pick = df.iloc[sorted(rng.choice(len(df), size=min(n, len(df)), replace=False))]
    lines = [f"# P-COLD machine-translation spot check ({MT_MODEL} @ {MT_REVISION[:8]})", "",
             f"{len(pick)} items drawn with seed 42 from {len(df)}. For each, a bilingual reader marks the English as "
             "**ok** (meaning and event type preserved), **minor** (wording off, meaning kept) or **wrong** "
             "(meaning or event type lost). Record the verdicts here; the counts are reported with H1.", ""]
    for _, r in pick.iterrows():
        lines += [f"## {r['pcold_id']} (label {r['basel_L1_label']})", "", f"**zh title:** {r['title']}", "",
                  f"**en title:** {r['title_en']}", "", f"**zh:** {r['text']}", "", f"**en:** {r['text_en']}", "",
                  "Verdict: ____", ""]
    SPOTCHECK.parent.mkdir(parents=True, exist_ok=True)
    SPOTCHECK.write_text("\n".join(lines), encoding="utf-8")
    return str(SPOTCHECK.relative_to(paths.ROOT))
