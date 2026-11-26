"""Shared helpers for the evaluation scripts."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from grounded.config import load_config  # noqa: E402
from grounded.extract import ntokens  # noqa: E402
from grounded.llm import LLM  # noqa: E402

DATA = ROOT / "data"
DOCS = DATA / "docs"
ANN = DATA / "annotations"
RES = ROOT / "results"


def load_manifest() -> list[dict]:
    return yaml.safe_load((ROOT / "eval" / "docs.yaml").read_text())["documents"]


def docs_for(split: str, only: list[str] | None = None) -> list[dict]:
    out = []
    for d in load_manifest():
        if split != "all" and d["split"] != split:
            continue
        if only and d["id"] not in only:
            continue
        p = DOCS / f"{d['id']}.json"
        if not p.exists():
            print(f"  [skip] {d['id']} not fetched (run eval/fetch_docs.py)")
            continue
        out.append({**d, "doc": json.loads(p.read_text())})
    return out


def rjson(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def wjson(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def article_text(doc: dict, pids: list[str] | None = None) -> str:
    keep = set(pids) if pids else None
    return "\n".join(f"[{p['pid']}] ({p['section']}) {p['text']}" for p in doc["paragraphs"]
                     if keep is None or p["pid"] in keep)


def judge_llms(cfg: dict, names: list[str] | None = None) -> list[LLM]:
    out = []
    for j in cfg["judges"]:
        if names and j["name"] not in names:
            continue
        out.append(LLM(j, None, name=j["name"]))
    return out


def content_of(run: dict) -> str:
    """All generated text a viewer would see: title, narration, on-screen text, posts."""
    from grounded.checks import surface_texts
    parts = [t for _, t in surface_texts(run.get("script"), run.get("posts")) if t and t.strip()]
    return "\n".join(dict.fromkeys(parts))


class VRAMMonitor:
    """Polls nvidia-smi for peak GPU memory (whole GPU, includes models Ollama keeps loaded)."""

    def __init__(self, interval: float = 0.5):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self.available = True

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak = max(self.peak, max(int(x) for x in out.split()))
            except Exception:
                self.available = False
                return
            time.sleep(self.interval)

    def __enter__(self):
        self.t = threading.Thread(target=self._poll, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join(timeout=2)

    @property
    def peak_mb(self):
        return self.peak if self.available else None


def article_for_judge(doc: dict, claims: list[str], budget: int) -> tuple[str, str]:
    """Full article if it fits the judge's budget, else the paragraphs most related to the claims."""
    full = article_text(doc)
    if ntokens(full) <= budget:
        return full, "full"
    from rank_bm25 import BM25Okapi

    from grounded.retrieve import _lex
    paras = doc["paragraphs"]
    bm = BM25Okapi([_lex(p["text"]) for p in paras])
    picked: list[int] = []
    for c in claims:
        sc = bm.get_scores(_lex(c))
        for i in sorted(range(len(paras)), key=lambda i: -sc[i])[:6]:
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(paras) and j not in picked:
                    picked.append(j)
    keep, used = [], 0
    for i in picked:
        t = ntokens(paras[i]["text"])
        if used + t > budget:
            break
        keep.append(i)
        used += t
    keep = sorted(set(keep) | {0, 1} if len(paras) > 1 else set(keep))
    return article_text(doc, [paras[i]["pid"] for i in keep]), "selected"
