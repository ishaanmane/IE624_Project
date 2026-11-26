"""Judge generated content against the source article.

Per output and per judge:
  1. claim extraction (done ONCE by the extractor judge, so all judges label the same claims)
  2. claim support labels vs the article: supported / contradicted / not_found -> faithfulness
  3. citation correctness: does the writer's cited evidence support the writer's claim?
  4. key-point coverage vs the annotated key points
  5. number traceability (code, no LLM): share of numbers in the content that appear in the source

  python eval/judge.py --split test --judges qwen3-8b gemini --extractor gemini
"""
import argparse

from common import ANN, RES, article_for_judge, content_of, docs_for, judge_llms, rjson, wjson

from grounded import prompts as P
from grounded.config import load_config
from grounded.llm import LLMError
from grounded.numbers import find_numbers, in_numbers
from grounded.schemas import AtomicClaims, ClaimJudgements, Coverage

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--tag", default="main")
ap.add_argument("--variants", nargs="+", default=["A", "B", "C"])
ap.add_argument("--judges", nargs="+", default=None)
ap.add_argument("--extractor", default=None, help="judge used for claim extraction (default: first judge)")
ap.add_argument("--force", action="store_true")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--parts", default="labels,cite,cover",
                help="labels,cite = claim support + citations (run now); cover = key-point coverage "
                     "(run after the annotations are reviewed; updates existing records)")
ap.add_argument("--follow", action="store_true",
                help="if this process is not the extractor, wait for the extractor's claim lists and keep going")
args = ap.parse_args()
PARTS = set(args.parts.split(","))

cfg = load_config()
if args.mock:
    cfg["judges"] = [{"name": "mock-a", "provider": "mock"}, {"name": "mock-b", "provider": "mock"}]
judges = judge_llms(cfg, args.judges)
ex_name = args.extractor or judges[0].name
extractor = judge_llms(cfg, [ex_name])[0]          # built even if it is not one of --judges
CAN_EXTRACT = ex_name in {j.name for j in judges}  # only the extractor's own process writes claim lists
BUDGET = {"gemini": 200000}


def budget(j):
    return BUDGET.get(j.provider, int(j.cfg.get("num_ctx", 32768) * 0.7))


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield i, xs[i:i + n]


def label_claims(j, doc, claims):
    out = [None] * len(claims)
    for off, chunk in batched(claims, 15):
        article, mode = article_for_judge(doc, chunk, budget(j))
        try:
            res = j.json("judge.label", P.JUDGE_LABEL_SYS, P.judge_label_user(article, chunk), ClaimJudgements,
                         ctx={"pairs": [(c, article) for c in chunk]}, temperature=0.0)
        except LLMError as e:
            print(f"  [judge error] {j.name}: {str(e)[:120]}")
            for k in range(len(chunk)):
                out[off + k] = {"label": "error", "paragraphs": [], "reason": "judge failed", "article_mode": mode}
            continue
        for jj in res.judgements:
            if 0 <= jj.index < len(chunk) and out[off + jj.index] is None:
                out[off + jj.index] = {"label": jj.label, "paragraphs": jj.paragraphs, "reason": jj.reason,
                                       "article_mode": mode}
    return [o or {"label": "not_found", "paragraphs": [], "reason": "judge returned no label",
                  "article_mode": "n/a"} for o in out]


def cite_check(j, run):
    units = run.get("units", {})
    pairs = []
    for c in run.get("accepted", []):
        ev = "\n".join(units[e]["text"] for e in c.get("evidence", []) if e in units)
        pairs.append((c["text"], ev or "(no valid evidence cited)"))
    labels = [None] * len(pairs)
    for off, chunk in batched(pairs, 10):
        res = j.json("judge.cite", P.JUDGE_CITE_SYS, P.judge_cite_user(chunk), ClaimJudgements,
                     ctx={"pairs": chunk}, temperature=0.0)
        for jj in res.judgements:
            if 0 <= jj.index < len(chunk):
                labels[off + jj.index] = jj.label
    return [l or "not_found" for l in labels]


def coverage(j, content, kps):
    if not kps or not content.strip():
        return [{"covered": "no"} for _ in kps]
    res = j.json("judge.cover", P.COVER_SYS, P.cover_user(content, [k["text"] for k in kps]), Coverage,
                 ctx={"content": content, "key_points": [k["text"] for k in kps]}, temperature=0.0)
    got = {i.index: i.covered for i in res.items}
    return [{"covered": got.get(i, "no")} for i in range(len(kps))]


def one_pass() -> int:
    """Judge everything that is ready. Returns how many outputs are still waiting for claim lists."""
    waiting = 0
    for d in docs_for(args.split):
        doc, ann = d["doc"], rjson(ANN / f"{d['id']}.json")
        kps = (ann or {}).get("key_points", [])
        doc_nums = [n for p in doc["paragraphs"] for n in find_numbers(p["text"])]
        for v in args.variants:
            run = rjson(RES / "runs" / args.tag / args.split / v / f"{d['id']}.json")
            if run is None:
                continue
            content = content_of(run) if not run.get("error") else ""
            ext_path = RES / "judge" / "_claims" / args.tag / args.split / v / f"{d['id']}.json"
            ext = rjson(ext_path)
            if ext is None and not CAN_EXTRACT:
                waiting += 1
                continue
            if ext is None or (args.force and CAN_EXTRACT):
                claims = []
                if content.strip():
                    try:
                        claims = extractor.json("judge.extract", P.JUDGE_EXTRACT_SYS, P.judge_extract_user(content),
                                                AtomicClaims, ctx={"content": content}, temperature=0.0).claims
                    except LLMError as e:
                        print(f"  [extract error] {v} {d['id']}: {str(e)[:120]} (will retry next run)")
                        continue
                ext = {"extractor": extractor.name, "claims": [c.strip() for c in claims if c.strip()]}
                wjson(ext_path, ext)
            nums = find_numbers(content)
            traced = sum(in_numbers(n, doc_nums) for n in nums)
            for j in judges:
                out = RES / "judge" / j.name / args.tag / args.split / v / f"{d['id']}.json"
                prev = rjson(out)
                if PARTS == {"cover"}:  # coverage-only pass after annotation review
                    if prev is None:
                        continue
                    cov = coverage(j, content, kps) if kps else []
                    prev["coverage_items"] = cov
                    prev["coverage"] = (sum({"yes": 1, "partial": 0.5}.get(c["covered"], 0) for c in cov) / len(cov)) if cov else None
                    prev["annotation_reviewed"] = bool((ann or {}).get("reviewed"))
                    prev["coverage_pending"] = False
                    wjson(out, prev)
                    print(f"[{j.name}] {v} {d['id']:<34} cover {prev['coverage']}")
                    continue
                if prev is not None and not args.force:
                    continue
                labels = label_claims(j, doc, ext["claims"]) if ext["claims"] else []
                try:
                    cites = cite_check(j, run) if run.get("accepted") and not run.get("error") else []
                except LLMError as e:
                    print(f"  [judge error] {j.name} citations: {str(e)[:120]}")
                    cites = []
                cov = []
                if "cover" in PARTS:
                    try:
                        cov = coverage(j, content, kps)
                    except LLMError as e:
                        print(f"  [judge error] {j.name} coverage: {str(e)[:120]}")
                labels_ok = [l for l in labels if l["label"] != "error"]
                n = len(labels_ok)
                rec = {
                    "doc_id": d["id"], "category": d["category"], "variant": v, "judge": j.name,
                    "failed": bool(run.get("error")) or not content.strip(),
                    "claims": [{"text": c, **l} for c, l in zip(ext["claims"], labels)],
                    "n_claims": n,
                    "supported": sum(l["label"] == "supported" for l in labels),
                    "contradicted": sum(l["label"] == "contradicted" for l in labels),
                    "not_found": sum(l["label"] == "not_found" for l in labels),
                    "judge_errors": len(labels) - n,
                    "faithfulness": (sum(l["label"] == "supported" for l in labels) / n) if n else None,
                    "citation_labels": cites,
                    "citation_correct": (sum(c == "supported" for c in cites) / len(cites)) if cites else None,
                    "coverage_items": cov,
                    "coverage": (sum({"yes": 1, "partial": 0.5}.get(c["covered"], 0) for c in cov) / len(cov)) if cov else None,
                    "numbers_total": len(nums), "numbers_traced": traced,
                    "number_traceability": traced / len(nums) if nums else None,
                    "annotation_reviewed": bool((ann or {}).get("reviewed")),
                    "coverage_pending": "cover" not in PARTS,
                }
                wjson(out, rec)
                f = rec["faithfulness"]
                print(f"[{j.name}] {v} {d['id']:<34} claims {n:>3}  faith {f if f is None else round(f, 2)}  "
                      f"cite {rec['citation_correct'] if rec['citation_correct'] is None else round(rec['citation_correct'], 2)}  "
                      f"cover {rec['coverage'] if rec['coverage'] is None else round(rec['coverage'], 2)}")
    return waiting


import time  # noqa: E402

while True:
    left = one_pass()
    if not left or not args.follow:
        if left:
            print(f"{left} outputs still have no claim list from {ex_name}. Re-run later or use --follow.")
        break
    print(f"waiting for {left} claim lists from {ex_name} ...")
    time.sleep(60)
