"""Hybrid retrieval with the pre-registered time guard (config/rag.yaml).

    dense   cosine on normalised MiniLM embeddings - exact, over every admissible chunk
    lexical TF-IDF (word 1-2) cosine - catches article numbers, names and rare terms
    fusion  reciprocal rank: sum_channel 1 / (60 + rank)

`admissible()` is the guard: when evaluating event e at date as_of, a precedent chunk is usable only if the last day
its date can denote is before as_of; e's own chunks and every chunk sharing e's source document are removed.
Regulation chunks are always admissible (see config). The guard runs BEFORE scoring, so nothing inadmissible can
ever be ranked.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..repro import sha256_file
from .corpus import CONFIG, build_corpus, load_config

CHUNKS, DENSE, MANIFEST = "chunks.parquet", "dense.npy", "manifest.json"


def out_dir(cfg: dict | None = None) -> Path:
    return paths.ROOT / (cfg or load_config())["outputs"]["dir"]


def embedder(cfg: dict | None = None) -> Callable[[Sequence[str]], np.ndarray]:
    """Pinned local MiniLM -> f(texts) = (n, 384) float32 unit vectors. Never reaches the network."""
    from sentence_transformers import SentenceTransformer

    cfg = cfg or load_config()
    e = cfg["embedding"]
    d = paths.ROOT / e["local_dir"]
    missing = [f for f in e["files"] if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"embedding model incomplete in {d} (missing {missing[:3]}) - run "
                                "`python -m scenariosense rag download`")
    m = SentenceTransformer(str(d), device="cpu", local_files_only=True)
    m.max_seq_length = e["max_seq_length"]

    def f(texts: Sequence[str]) -> np.ndarray:
        return m.encode(list(texts), batch_size=e["batch_size"], normalize_embeddings=e["normalize"],
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    return f


def admissible(chunks: pd.DataFrame, as_of=None, exclude_event_id: str | None = None,
               collections: Sequence[str] | None = None, regulators: Sequence[str] | None = None) -> np.ndarray:
    """Boolean mask of chunks usable for a query (the prereg leakage guard + optional filters)."""
    ok = np.ones(len(chunks), dtype=bool)
    is_reg = (chunks["collection"] == "regulation").to_numpy()
    if as_of is not None:
        cut = pd.Timestamp(as_of)
        ok &= is_reg | (chunks["date_hi"].notna() & (chunks["date_hi"] < cut)).to_numpy()
    if exclude_event_id:
        own = chunks["event_id"] == exclude_event_id
        urls = set(chunks.loc[own, "source_url"])
        ok &= ~(own | chunks["source_url"].isin(urls) & ~chunks["collection"].eq("regulation")).to_numpy()
    if collections:
        ok &= chunks["collection"].isin(collections).to_numpy()
    if regulators:
        ok &= (chunks["regulator"].isin(regulators) | chunks["collection"].eq("regulation")).to_numpy()
    return ok


@dataclass
class Hit:
    chunk_id: str
    score: float
    dense_rank: int | None
    lexical_rank: int | None
    row: dict

    def as_dict(self) -> dict:
        r = {k: (v.isoformat()[:10] if isinstance(v, pd.Timestamp) else v) for k, v in self.row.items()}
        return {"chunk_id": self.chunk_id, "score": round(self.score, 6), "dense_rank": self.dense_rank,
                "lexical_rank": self.lexical_rank, **r}


class RagIndex:
    def __init__(self, chunks: pd.DataFrame, dense: np.ndarray, embed: Callable, cfg: dict, manifest: dict | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        if len(chunks) != len(dense):
            raise ValueError("chunks and embeddings differ in length")
        self.chunks, self.dense, self.embed, self.cfg = chunks.reset_index(drop=True), dense, embed, cfg
        self.manifest = manifest or {}
        lx = cfg["retrieval"]["lexical"]
        self._tfidf = TfidfVectorizer(analyzer=lx["analyzer"], ngram_range=tuple(lx["ngram_range"]),
                                      min_df=lx["min_df"], sublinear_tf=lx["sublinear_tf"], lowercase=lx["lowercase"])
        self._lex = self._tfidf.fit_transform(self.chunks["text"].tolist())
        self._pos = {c: i for i, c in enumerate(self.chunks["chunk_id"])}

    # --- build / load
    @classmethod
    def build(cls, embed: Callable | None = None, cfg: dict | None = None, chunks: pd.DataFrame | None = None,
              save: bool = True, progress: Callable[[str], None] | None = print) -> "RagIndex":
        cfg = cfg or load_config()
        info = {}
        if chunks is None:
            chunks, info = build_corpus(cfg=cfg)
        embed = embed or embedder(cfg)
        if cfg["embedding"].get("threads"):
            import torch

            torch.set_num_threads(int(cfg["embedding"]["threads"]))
        # resumable: each block is cached under the hash of (model revision, its texts); a crash loses one block
        cache = (out_dir(cfg) / "_embed_cache") if save else None
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
        t0, parts, step = time.time(), [], 512
        for k in range(0, len(chunks), step):
            texts = chunks["text"].iloc[k:k + step].tolist()
            key = hashlib.sha256((cfg["embedding"]["revision"] + "\x1e" + "\x1f".join(texts)).encode()).hexdigest()
            f = cache / f"{key[:24]}.npy" if cache else None
            if f is not None and f.exists():
                parts.append(np.load(f))
            else:
                v = embed(texts)
                if f is not None:
                    np.save(f, v)
                parts.append(v)
            if progress:
                progress(f"embedded {min(k + step, len(chunks))} / {len(chunks)}")
        dense = np.concatenate(parts) if parts else np.zeros((0, 384), np.float32)
        manifest = {**info, "rag_config_sha256": sha256_file(CONFIG), "embedding_model": cfg["embedding"]["id"],
                    "embedding_revision": cfg["embedding"]["revision"], "dim": int(dense.shape[1]),
                    "embed_seconds": round(time.time() - t0, 1), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        idx = cls(chunks, dense, embed, cfg, manifest)
        if save:
            idx.save()
        return idx

    def save(self, d: Path | None = None) -> Path:
        d = d or out_dir(self.cfg)
        d.mkdir(parents=True, exist_ok=True)
        self.chunks.to_parquet(d / CHUNKS, index=False)
        np.save(d / DENSE, self.dense)
        m = {**self.manifest, "chunks_sha256": sha256_file(d / CHUNKS), "dense_sha256": sha256_file(d / DENSE)}
        (d / MANIFEST).write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
        self.manifest = m
        return d

    @classmethod
    def load(cls, embed: Callable | None = None, cfg: dict | None = None, d: Path | None = None) -> "RagIndex":
        cfg = cfg or load_config()
        d = d or out_dir(cfg)
        if not (d / MANIFEST).exists():
            raise FileNotFoundError(f"no RAG index in {d} - run `python -m scenariosense rag build`")
        m = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
        for f, key in ((CHUNKS, "chunks_sha256"), (DENSE, "dense_sha256")):
            if sha256_file(d / f) != m[key]:
                raise ValueError(f"{d / f} does not match its hash in {MANIFEST}")
        if m.get("rag_config_sha256") != sha256_file(CONFIG):
            m["warning"] = "config/rag.yaml changed since this index was built - rebuild before reporting results"
        return cls(pd.read_parquet(d / CHUNKS), np.load(d / DENSE), embed or embedder(cfg), cfg, m)

    # --- query
    def get(self, chunk_id: str) -> dict | None:
        i = self._pos.get(chunk_id)
        return None if i is None else self.chunks.iloc[i].to_dict()

    def is_admissible(self, chunk_id: str, as_of=None, exclude_event_id: str | None = None) -> bool:
        i = self._pos.get(chunk_id)
        return i is not None and bool(admissible(self.chunks, as_of, exclude_event_id)[i])

    def search(self, query: str, k: int | None = None, as_of=None, exclude_event_id: str | None = None,
               collections: Sequence[str] | None = None, regulators: Sequence[str] | None = None) -> list[Hit]:
        r = self.cfg["retrieval"]
        k = k or r["k"]
        mask = admissible(self.chunks, as_of, exclude_event_id, collections, regulators)
        cand = np.flatnonzero(mask)
        if not len(cand):
            return []
        n = r["candidates_per_channel"]
        q = self.embed([query])[0]
        dense = self.dense[cand] @ q
        lex = (self._lex[cand] @ self._tfidf.transform([query]).T).toarray().ravel()
        d_order = cand[np.argsort(-dense, kind="stable")[:n]]
        l_order = cand[np.argsort(-lex, kind="stable")[:n]]
        l_order = l_order[lex[np.searchsorted(cand, l_order)] > 0]          # no lexical overlap -> no lexical rank
        kk = r["fusion"]["k"]
        score: dict[int, float] = {}
        d_rank = {int(i): j + 1 for j, i in enumerate(d_order)}
        l_rank = {int(i): j + 1 for j, i in enumerate(l_order)}
        for ranks in (d_rank, l_rank):
            for i, rk in ranks.items():
                score[i] = score.get(i, 0.0) + 1.0 / (kk + rk)
        per_event: dict[str, int] = {}
        hits = []
        for i in sorted(score, key=lambda i: (-score[i], i)):
            row = self.chunks.iloc[i]
            ev = row["event_id"] or row["chunk_id"]
            if per_event.get(ev, 0) >= r["max_chunks_per_event"]:
                continue
            per_event[ev] = per_event.get(ev, 0) + 1
            hits.append(Hit(row["chunk_id"], score[i], d_rank.get(i), l_rank.get(i), row.to_dict()))
            if len(hits) == k:
                break
        return hits
