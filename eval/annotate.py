"""Draft key-point annotations with the judge model, for the team to review.

Writes data/annotations/<id>.json with "reviewed": false and data/annotations/<id>.md (easy reading).
A reviewer edits the JSON (fix points, add/remove paragraph ids) and sets "reviewed": true.
The analysis reports how many annotations were human-reviewed.

  python eval/annotate.py --judge gemini
"""
import argparse

from common import ANN, article_for_judge, docs_for, judge_llms, rjson, wjson

from grounded import prompts as P
from grounded.config import load_config
from grounded.llm import LLMError
from grounded.schemas import KeyPoints

ap = argparse.ArgumentParser()
ap.add_argument("--judge", default="gemini")
ap.add_argument("--split", default="all")
ap.add_argument("--force", action="store_true")
ap.add_argument("--mock", action="store_true")
args = ap.parse_args()

cfg = load_config()
if args.mock:
    cfg["judges"] = [{"name": args.judge, "provider": "mock"}]
llm = judge_llms(cfg, [args.judge])[0]

for d in docs_for(args.split):
    out = ANN / f"{d['id']}.json"
    old = rjson(out)
    if old and (old.get("reviewed") or not args.force):
        continue
    doc = d["doc"]
    article, mode = article_for_judge(doc, [doc["title"]], 60000 if llm.provider == "gemini" else 24000)
    try:
        kp = llm.json("annotate", P.ANNOTATE_SYS, P.annotate_user(article), KeyPoints,
                      ctx={"paragraphs": doc["paragraphs"]}, temperature=0.0)
    except LLMError as e:
        print(f"[!!] {d['id']}: {str(e)[:160]}  (re-run later, finished docs are skipped)")
        continue
    valid = {p["pid"] for p in doc["paragraphs"]}
    pts = [{"text": k.text, "paragraphs": [p for p in k.paragraphs if p in valid]} for k in kp.key_points]
    rec = {"doc_id": d["id"], "title": doc["title"], "drafted_by": llm.name, "article_mode": mode,
           "reviewed": False, "reviewer": "", "key_points": pts}
    wjson(out, rec)
    text = {p["pid"]: p for p in doc["paragraphs"]}
    md = [f"# {doc['title']}\n\n{d['url']}\n\nEdit {out.name}, then set \"reviewed\": true.\n"]
    for i, k in enumerate(pts):
        md.append(f"\n## KP{i}: {k['text']}\n")
        for pid in k["paragraphs"]:
            md.append(f"- **{pid}** ({text[pid]['section']}): {text[pid]['text'][:600]}\n")
    out.with_suffix(".md").write_text("".join(md))
    print(f"[ok] {d['id']}: {len(pts)} key points")
