"""Render the saved A, B and C test outputs for one document as videos, for a side-by-side look.

Nothing is regenerated: each video is made from the result the evaluation scored, so what you watch is
exactly what the judges saw.

  python eval/render_arms.py --doc blog-anthropic-agents
  -> runs/arms_<doc>_A/video.mp4, runs/arms_<doc>_B/video.mp4, runs/arms_<doc>_C/video.mp4

These folders do not end in _ui, so the studio's 5-minute video cleanup never touches them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grounded.cli import make_media  # noqa: E402
from grounded.config import ROOT, load_config  # noqa: E402
from grounded.log import RunLog  # noqa: E402
from grounded.package import preview_html  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--doc", required=True, help="doc_id from eval/docs.yaml, e.g. blog-anthropic-agents")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--variants", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--silent", action="store_true", help="silent narration track (no Kokoro), for testing")
    a = ap.parse_args(argv)

    cfg = load_config(None, {"tts": {"engine": "silent"}} if a.silent else None)
    for v in a.variants:
        src = ROOT / "results" / "runs" / a.tag / a.split / v / f"{a.doc}.json"
        if not src.exists():
            print(f"[{v}] no saved run at {src}")
            continue
        summary = json.loads(src.read_text())
        if summary.get("error"):
            print(f"[{v}] the evaluated run failed ({summary['error']}), nothing to render")
            continue
        cfg["video"]["brand"] = f"Arm {v}"  # every video otherwise says "GROUNDED", which A and B are not
        run = ROOT / "runs" / f"arms_{a.doc}_{v}"
        run.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        summary["media"] = make_media(run, summary, cfg, RunLog(run))
        (run / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        preview_html(summary, run)
        m = summary["media"] or {}
        print(f"[{v}] {run / 'video.mp4'}  {m.get('duration_s', 0):.1f} s video, made in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
