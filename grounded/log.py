"""Run directory and event logging (passages, drafts, verdicts, revisions, timings)."""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

from .config import ROOT


def slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:n] or "doc"


class RunLog:
    """Everything one pipeline run produces lives in runs/<stamp>_<doc>_<variant>/."""

    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.dir / "events.jsonl"
        self.t0 = time.time()

    @classmethod
    def new(cls, doc_id: str, variant: str, base: Path | None = None) -> "RunLog":
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = base or ROOT / "runs"
        return cls(base / f"{stamp}_{slug(doc_id)}_{variant}")

    def event(self, kind: str, **data) -> None:
        rec = {"t": round(time.time() - self.t0, 3), "kind": kind, **data}
        with self.events_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def save(self, name: str, obj) -> Path:
        p = self.dir / name
        if isinstance(obj, (dict, list)):
            p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
        else:
            p.write_text(str(obj))
        return p

    def load(self, name: str):
        p = self.dir / name
        return json.loads(p.read_text()) if p.exists() else None


class NullLog(RunLog):
    """Used when we do not want files (e.g. quick tests)."""

    def __init__(self):  # noqa: D401
        self.dir = None
        self.t0 = time.time()

    def event(self, kind: str, **data) -> None:
        pass

    def save(self, name: str, obj):
        return None

    def load(self, name: str):
        return None
