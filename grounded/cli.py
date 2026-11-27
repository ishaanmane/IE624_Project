"""Command line interface.

  python -m grounded make <url-or-pdf> [--variant C] [--no-video] [--mock]
  python -m grounded render <run_dir>
  python -m grounded approve <run_dir> --by "Name" [--accept-flagged]
  python -m grounded extract <url-or-pdf>
  python -m grounded doctor
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import ROOT, load_config


def _cfg(args) -> dict:
    over = {}
    if getattr(args, "mock", False):
        over = {"llm": {"provider": "mock"}, "embed": {"provider": "hash"}, "tts": {"engine": "silent"}}
    if getattr(args, "model", None):
        over.setdefault("llm", {})["model"] = args.model
    if getattr(args, "skill", None):
        over.setdefault("pipeline", {})["writer_skill"] = args.skill
    return load_config(args.config, over)


def make_media(run_dir: Path, summary: dict, cfg: dict, log=None) -> dict | None:
    from .media.render import render, scene_context
    from .media.tts import narrate

    if not summary.get("script") or not summary["script"].get("scenes"):
        return None
    script, ctx = scene_context(summary)
    t0 = time.time()
    tl = narrate([s["narration"] for s in script["scenes"]], run_dir / "audio", cfg["tts"],
                 cfg["video"]["scene_pad_s"], log)
    t1 = time.time()
    r = render(script, tl, run_dir / "video.mp4", ctx, cfg["video"], log)
    info = {"tts_engine": tl["engine"], "tts_speed": tl["speed"], "duration_s": tl["duration"],
            "tts_seconds": round(t1 - t0, 2), "render_seconds": round(time.time() - t1, 2), **r}
    (run_dir / "timeline.json").write_text(json.dumps(tl, indent=2))
    if log:
        log.event("media", **info)
    return info


def cmd_make(args) -> Path:
    from .extract import load_document
    from .graph import Pipeline, summarize
    from .log import RunLog
    from .package import preview_html

    cfg = _cfg(args)
    print(f"[make] extracting {args.source}")
    doc = load_document(args.source)
    log = RunLog.new(doc["doc_id"], args.variant)
    log.save("doc.json", doc)
    log.save("config.json", cfg)
    print(f"[make] {doc['title']!r}: {len(doc['paragraphs'])} paragraphs, ~{doc['n_tokens']} tokens -> {log.dir}")

    def on_step(node, state):
        extra = ""
        if node == "verify":
            labels = {k: v["label"] for k, v in state.get("verdicts", {}).items()}
            extra = " " + json.dumps(labels)
        elif node == "revise":
            extra = f" round {state.get('round')}"
        elif node == "sanitize":
            extra = f" {state.get('sanitized')} -> " + ("ok" if state["surface"]["ok"] else str(state["surface"]["hard_issues"][:2]))
        elif node == "surface":
            extra = " ok" if state["surface"]["ok"] else f" issues: {state['surface']['issues'][:2]}"
        print(f"[make]   {node}{extra}")

    pipe = Pipeline(cfg, log)
    state = pipe.run(doc, args.variant, on_step)
    summary = summarize(state, pipe.llm)
    if state.get("error"):
        print(f"[make] ERROR: {state['error']}")
    if not args.no_video and not state.get("error"):
        print("[make] narrating and rendering video ...")
        summary["media"] = make_media(log.dir, summary, cfg, log)
    log.save("result.json", summary)
    p = preview_html(summary, log.dir)
    print(f"[make] done in {summary['seconds']} s (+ media). Review: {p}")
    print(f"[make] approve with: python -m grounded approve {log.dir} --by \"<your name>\"")
    return log.dir


def cmd_render(args):
    from .log import RunLog
    from .package import preview_html

    cfg = _cfg(args)
    run = Path(args.run_dir)
    summary = json.loads((run / "result.json").read_text())
    summary["media"] = make_media(run, summary, cfg, RunLog(run))
    (run / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(preview_html(summary, run))


def cmd_approve(args):
    from .package import approve
    print(approve(Path(args.run_dir), args.by, args.accept_flagged))


def cmd_extract(args):
    from .chunk import chunk_document
    from .extract import load_document

    cfg = _cfg(args)
    doc = load_document(args.source)
    ch = chunk_document(doc, cfg["retrieval"]["chunk_tokens"], cfg["retrieval"]["min_chunk_tokens"])
    print(f"{doc['title']}\n{len(doc['paragraphs'])} paragraphs, {len(ch)} chunks, ~{doc['n_tokens']} tokens, "
          f"references stripped: {doc.get('references_stripped')}")
    for p in doc["paragraphs"][: args.n]:
        print(f"{p['pid']:>5} | {p['section'][:28]:<28} | p.{p.get('page') or '-'} | {p['text'][:90]}")
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False))


def cmd_doctor(args):
    import requests

    cfg = _cfg(args)
    ok = True

    def line(name, good, note=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'OK' if good else '!!'}] {name} {note}")

    print("Grounded doctor")
    line("ffmpeg", shutil.which("ffmpeg"))
    try:
        tags = {m["name"] for m in requests.get(cfg["llm"]["host"] + "/api/tags", timeout=5).json()["models"]}
        line("ollama server", True)
        needed = {cfg["llm"]["model"], cfg["embed"]["model"]} | {j["model"] for j in cfg["judges"] if j["provider"] == "ollama"}
        for m in sorted(needed):
            have = m in tags or (m + ":latest") in tags
            line(f"ollama model {m}", have, "" if have else f"-> ollama pull {m}")
    except Exception as e:
        line("ollama server", False, f"({e}) -> start it: ollama serve")
    import os
    line("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY"), "(only needed for the Gemini judge)")
    py = cfg["tts"].get("python") or sys.executable
    r = subprocess.run([py, "-c", "import kokoro, soundfile; print('ok')"], capture_output=True, text=True)
    line(f"kokoro in {py}", r.returncode == 0, "" if r.returncode == 0 else "-> see README (TTS)")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        line("GPU", out, out)
    except FileNotFoundError:
        line("GPU", False, "nvidia-smi not found")
    print("All good." if ok else "Fix the items marked !! above.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="grounded")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("source")
    m.add_argument("--variant", default="C", choices=["A", "B", "C"])
    m.add_argument("--no-video", action="store_true")
    m.add_argument("--mock", action="store_true", help="rule-based LLM + hash embeddings + silent TTS")
    m.add_argument("--model", default=None)
    m.add_argument("--skill", default=None, help="writer style guide in skills/<name>/SKILL.md, e.g. scriptwriting "
                                                 "(not part of the frozen evaluation)")
    r = sub.add_parser("render")
    r.add_argument("run_dir")
    r.add_argument("--mock", action="store_true")
    a = sub.add_parser("approve")
    a.add_argument("run_dir")
    a.add_argument("--by", required=True)
    a.add_argument("--accept-flagged", action="store_true")
    e = sub.add_parser("extract")
    e.add_argument("source")
    e.add_argument("-n", type=int, default=25)
    e.add_argument("--out", default=None)
    sub.add_parser("doctor")
    args = ap.parse_args(argv)
    {"make": cmd_make, "render": cmd_render, "approve": cmd_approve, "extract": cmd_extract,
     "doctor": cmd_doctor}[args.cmd](args)


if __name__ == "__main__":
    main()
