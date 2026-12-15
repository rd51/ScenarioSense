"""S3 retrieval and the evidence gate (config/rag.yaml).

corpus.py  chunks: UAE decision documents, US event descriptions, CBUAE C 1/2026 (full text or verified index)
index.py   hybrid dense (MiniLM) + lexical (TF-IDF) retrieval, fused by reciprocal rank, behind the prereg time guard
gate.py    the evidence gate: citations admissible, quotes verbatim, numbers from quotes or fitted models only
"""
