"""Run variants A/B/C over a split (text outputs only; media is evaluated on representative videos).

Same base model, prompts, decoding and seed for every variant. Resume-safe: existing outputs are skipped.

  python eval/run_variants.py --split dev
  python eval/run_variants.py --split test --variants A B C
"""
import argparse
import time

from common import RES, VRAMMonitor, docs_for, wjson

from grounded.config import load_config
from grounded.graph import Pipeline, summarize
from grounded.log import RunLog

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--variants", nargs="+", default=["A", "B", "C"])
ap.add_argument("--only", nargs="*")
ap.add_argument("--force", action="store_true")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--tag", default="main", help="results subfolder, e.g. main / bm25 / dense for ablations")
ap.add_argument("--retrieval-mode", default=None, choices=[None, "bm25", "dense", "hybrid"])
args = ap.parse_args()

over = {}
if args.mock:
    over = {"llm": {"provider": "mock"}, "embed": {"provider": "hash"}}
if args.retrieval_mode:
    over.setdefault("retrieval", {})["mode"] = args.retrieval_mode
cfg = load_config(overrides=over)
docs = docs_for(args.split, args.only)
print(f"{len(docs)} documents, variants {args.variants}, model {cfg['llm']['model']}")

for d in docs:
    for v in args.variants:
        out = RES / "runs" / args.tag / args.split / v / f"{d['id']}.json"
        if out.exists() and not args.force:
            continue
        log = RunLog(RES / "logs" / args.tag / args.split / v / d["id"])
        log.events_path.unlink(missing_ok=True)
        pipe = Pipeline(cfg, log)
        t0 = time.time()
        with VRAMMonitor() as mon:
            state = pipe.run(d["doc"], v)
        sm = summarize(state, pipe.llm)
        sm.update({"category": d["category"], "split": d["split"], "doc_id": d["id"],
                   "peak_vram_mb": mon.peak_mb, "wall_seconds": round(time.time() - t0, 2),
                   "model": cfg["llm"]["model"], "retrieval_mode": cfg["retrieval"]["mode"]})
        wjson(out, sm)
        flag = f"ERROR {sm['error']}" if sm["error"] else \
            f"{len(sm['accepted'])} claims, {len(sm['flagged'])} flagged, {sm['revision_rounds']} rounds"
        print(f"[{v}] {d['id']:<34} {sm['wall_seconds']:>6.1f}s  {flag}")
