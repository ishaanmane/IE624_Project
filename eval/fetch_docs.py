"""Download and extract every document in eval/docs.yaml into data/docs/<id>.json.

  python eval/fetch_docs.py            # all
  python eval/fetch_docs.py --only blog-anthropic-contextual
"""
import argparse
import time

from common import DOCS, load_manifest, wjson

from grounded.extract import load_document

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

ok, bad = 0, []
for d in load_manifest():
    if args.only and d["id"] not in args.only:
        continue
    out = DOCS / f"{d['id']}.json"
    if out.exists() and not args.force:
        ok += 1
        continue
    try:
        doc = load_document(d["url"])
        doc["doc_id"] = d["id"]
        doc["category"] = d["category"]
        wjson(out, doc)
        print(f"[ok] {d['id']:<34} {len(doc['paragraphs']):>4} paras ~{doc['n_tokens']:>6} tok  {doc['title'][:60]}")
        ok += 1
    except Exception as e:
        print(f"[!!] {d['id']}: {e}")
        bad.append(d["id"])
    time.sleep(1.0)
print(f"\n{ok} documents ready, {len(bad)} failed: {bad}")
if bad:
    print("Failed pages often block scrapers. Save the page as PDF or HTML and set `url:` to the local file path.")
