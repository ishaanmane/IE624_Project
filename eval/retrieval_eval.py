"""Retrieval quality against annotated evidence paragraphs.

(1) Key-point queries: each annotated key point is a query; a chunk is relevant if it contains
    any of the key point's annotated paragraphs. Recall@k and MRR for bm25 / dense / hybrid.
(2) Evidence-pack recall: share of annotated evidence paragraphs that the planner-driven
    evidence pack of variant B/C actually contained (end-to-end retrieval quality).
Relevance labels are incomplete (only annotated paragraphs count), so absolute values are lower bounds.

  python eval/retrieval_eval.py --split test
"""
import argparse

from common import ANN, RES, docs_for, rjson, wjson

from grounded.chunk import chunk_document
from grounded.config import load_config
from grounded.embed import Embedder
from grounded.retrieve import DocIndex

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--tag", default="main")
ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
ap.add_argument("--mock", action="store_true")
args = ap.parse_args()

cfg = load_config(overrides={"embed": {"provider": "hash"}} if args.mock else None)
emb = Embedder(cfg["embed"])
rc = cfg["retrieval"]
rows, packs = [], []
for d in docs_for(args.split):
    ann = rjson(ANN / f"{d['id']}.json")
    if not ann:
        continue
    chunks = chunk_document(d["doc"], rc["chunk_tokens"], rc["min_chunk_tokens"])
    idx = DocIndex(chunks, emb, "hybrid", rc["rrf_k"])
    for kp in ann["key_points"]:
        gold = set(kp["paragraphs"])
        if not gold:
            continue
        rel = [bool(gold & set(c["pids"])) for c in chunks]
        if not any(rel):
            continue
        for mode in ("bm25", "dense", "hybrid"):
            ranking = idx.rank(kp["text"], mode)
            first = next((r for r, i in enumerate(ranking) if rel[i]), None)
            rec = {"doc_id": d["id"], "category": d["category"], "mode": mode,
                   "mrr": 1.0 / (first + 1) if first is not None else 0.0}
            for k in args.ks:
                hit = {p for i in ranking[:k] for p in chunks[i]["pids"]} & gold
                rec[f"recall@{k}"] = len(hit) / len(gold)
            rows.append(rec)
    all_gold = {p for kp in ann["key_points"] for p in kp["paragraphs"]}
    for v in ("B", "C"):
        run = rjson(RES / "runs" / args.tag / args.split / v / f"{d['id']}.json")
        if run and all_gold:
            got = set(run.get("evidence_pids", []))
            packs.append({"doc_id": d["id"], "category": d["category"], "variant": v,
                          "pack_recall": len(got & all_gold) / len(all_gold), "pack_size": len(run.get("evidence", []))})


def mean(xs):
    return sum(xs) / len(xs) if xs else None


summary = {}
for mode in ("bm25", "dense", "hybrid"):
    rs = [r for r in rows if r["mode"] == mode]
    summary[mode] = {k: mean([r[k] for r in rs]) for k in ["mrr"] + [f"recall@{k}" for k in args.ks]}
    summary[mode]["n_queries"] = len(rs)
for v in ("B", "C"):
    ps = [p for p in packs if p["variant"] == v]
    summary[f"pack_{v}"] = {"pack_recall": mean([p["pack_recall"] for p in ps]), "n_docs": len(ps)}
wjson(RES / "retrieval" / args.tag / f"{args.split}.json", {"summary": summary, "rows": rows, "packs": packs})
for k, v in summary.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
