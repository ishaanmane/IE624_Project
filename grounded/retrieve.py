"""Per-document index: FAISS (dense) + BM25 (lexical), fused with reciprocal rank fusion.

Retrieval is restricted to the submitted document.
"""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from .embed import Embedder, tokenize

STOP = set("""a an the of to in on for and or is are was were be been with by as at from that this these those it its
into than then which who what how why when where does do did can could would should may might will about over under
their there they them we our you your his her he she not no yes""".split())


def _lex(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOP]


class DocIndex:
    def __init__(self, chunks: list[dict], embedder: Embedder | None, mode: str = "hybrid", rrf_k: int = 60):
        import faiss

        self.chunks = chunks
        self.by_id = {c["eid"]: c for c in chunks}
        self.mode = mode
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([_lex(c["embed_text"]) for c in chunks])
        self.embedder = embedder
        self.index = None
        if mode in ("dense", "hybrid") and embedder is not None:
            vecs = embedder.docs([c["embed_text"] for c in chunks])
            self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)

    def rank_bm25(self, q: str) -> list[int]:
        scores = self.bm25.get_scores(_lex(q))
        return [int(i) for i in np.argsort(-scores, kind="stable")]

    def rank_dense(self, q: str) -> list[int]:
        qv = self.embedder.query(q)
        _, idx = self.index.search(qv, len(self.chunks))
        return [int(i) for i in idx[0] if i >= 0]

    def rank(self, q: str, mode: str | None = None) -> list[int]:
        mode = mode or self.mode
        if mode == "bm25" or self.index is None:
            return self.rank_bm25(q)
        if mode == "dense":
            return self.rank_dense(q)
        fused: dict[int, float] = {}
        for ranking in (self.rank_bm25(q), self.rank_dense(q)):
            for r, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
        return sorted(fused, key=lambda i: -fused[i])

    def search(self, q: str, k: int, mode: str | None = None) -> list[dict]:
        return [self.chunks[i] for i in self.rank(q, mode)[:k]]


def gather_evidence(index: DocIndex, questions: list[str], top_k: int, max_evidence: int,
                    always_first: bool = True) -> tuple[list[str], dict]:
    """Round-robin over questions so each question gets its best chunks in first.

    Returns (evidence ids in document order, per-question hits for the log).
    The first chunk of the document (title/abstract/lead) is always included because
    the main contribution is almost always stated there.
    """
    hits = {q: [c["eid"] for c in index.search(q, top_k)] for q in questions}
    chosen: list[str] = []
    if always_first and index.chunks:
        chosen.append(index.chunks[0]["eid"])
    for r in range(top_k):
        for q in questions:
            if r < len(hits[q]) and hits[q][r] not in chosen:
                chosen.append(hits[q][r])
            if len(chosen) >= max_evidence:
                break
        if len(chosen) >= max_evidence:
            break
    order = {c["eid"]: i for i, c in enumerate(index.chunks)}
    return sorted(chosen, key=lambda e: order[e]), hits
