"""Config loading. config.yaml is tracked (no secrets). Keys live in .env."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict = {
    "llm": {
        "provider": "ollama",
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "host": "http://localhost:11434",
        "temperature": 0.2,
        "top_p": 0.9,
        "seed": 7,
        "num_ctx": 32768,
        "think": False,
        "timeout_s": 240,        # per call; a timeout is retried once with a new seed
        "repeat_penalty": 1.05,  # mild, stops small models looping inside JSON strings
        "max_tokens": {},        # per-role overrides of llm.MAX_TOKENS
    },
    "embed": {
        "provider": "ollama",  # ollama | st | hash
        "model": "qwen3-embedding:0.6b",
        "st_model": "Qwen/Qwen3-Embedding-0.6B",
        "host": "http://localhost:11434",
        "query_instruction": "Given a question about a technical article, retrieve the passages that answer it",
        "batch": 16,
    },
    "retrieval": {
        "mode": "hybrid",  # dense | bm25 | hybrid
        "chunk_tokens": 400,
        "min_chunk_tokens": 60,
        "top_k": 4,
        "max_evidence": 10,
        "rrf_k": 60,
        "revise_top_k": 3,
    },
    "pipeline": {
        "max_revisions": 2,
        "surface_fix_rounds": 1,
        "on_unresolved": "drop",  # drop | keep_flagged
        "min_claims": 4,
        "max_claims": 7,
        "narration_words": [110, 145],
        "full_article_max_tokens": 24000,
        "writer_skill": None,  # e.g. "scriptwriting" (skills/<name>/SKILL.md). Off for the frozen evaluation.
    },
    "judges": [
        {"name": "qwen3-8b", "provider": "ollama", "model": "qwen3:8b", "num_ctx": 32768},
        {"name": "gemini", "provider": "gemini", "model": "gemini-3.8-flash"},
    ],
    "tts": {
        "engine": "kokoro",  # kokoro | silent
        "python": "",  # interpreter with kokoro installed; empty = this venv
        "lang_code": "a",
        "voice": "am_michael",
        "speed": 1.0,
        "target_seconds": [45, 58],
        "words_per_second": 2.6,
    },
    "video": {
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "crf": 20,
        "preset": "veryfast",
        "brand": "Grounded",
        "handle": "@grounded.ai",
        "scene_pad_s": 0.35,
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_env(path: Path | None = None) -> None:
    """Minimal .env loader (no extra dependency)."""
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    load_env()
    path = Path(path) if path else ROOT / "config.yaml"
    user = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = _merge(DEFAULTS, user or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg
