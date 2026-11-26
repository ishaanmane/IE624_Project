"""Embedding backends.

- ollama: Qwen3-Embedding-0.6B served by Ollama (/api/embed). Default; no torch needed.
- st:     the same model through sentence-transformers (needs torch + CUDA build).
- hash:   deterministic hashing bag-of-words. Only for tests / no-GPU dry runs.

Qwen3-Embedding is instruction-aware: queries get "Instruct: ...\\nQuery: ..." and
documents are embedded as-is. Vectors are L2-normalised so inner product = cosine.
Document embeddings are cached in .cache/emb/.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import requests

from .config import ROOT

CACHE = ROOT / ".cache" / "emb"


def _norm(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    if m.ndim == 1:
        m = m[None, :]
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-9)


class Embedder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.provider = cfg["provider"]
        self._st = None

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.cfg['st_model'] if self.provider == 'st' else self.cfg['model']}"

    def _raw(self, texts: list[str]) -> np.ndarray:
        if self.provider == "hash":
            return _hash_embed(texts)
        if self.provider == "ollama":
            out = []
            b = int(self.cfg.get("batch", 16))
            for i in range(0, len(texts), b):
                r = requests.post(f"{self.cfg['host']}/api/embed",
                                  json={"model": self.cfg["model"], "input": texts[i:i + b]}, timeout=300)
                r.raise_for_status()
                out.extend(r.json()["embeddings"])
            return np.array(out, dtype="float32")
        if self.provider == "st":
            if self._st is None:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.cfg["st_model"])
            return self._st.encode(texts, batch_size=int(self.cfg.get("batch", 16)), normalize_embeddings=True)
        raise ValueError(f"unknown embed provider {self.provider}")

    def docs(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha1((self.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()
        path = CACHE / f"{key}.npy"
        if path.exists():
            return np.load(path)
        m = _norm(self._raw(texts))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, m)
        return m

    def query(self, q: str) -> np.ndarray:
        if self.provider == "hash":
            return _norm(self._raw([q]))
        text = f"Instruct: {self.cfg['query_instruction']}\nQuery: {q}"
        return _norm(self._raw([text]))


TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return TOK.findall(text.lower())


def _hash_embed(texts: list[str], dim: int = 512) -> np.ndarray:
    m = np.zeros((len(texts), dim), dtype="float32")
    for i, t in enumerate(texts):
        toks = tokenize(t)
        for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
            h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
            m[i, h % dim] += 1.0 if (h >> 9) & 1 else -1.0
    return m
