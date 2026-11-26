"""Blinded human rating of a subset, and agreement with the automatic judges.

  python eval/human_eval.py make --docs 6 --claims 60     # writes results/human/
  # each rater fills rater1_outputs.csv / rater1_claims.csv (copy to rater2_*), working independently
  python eval/human_eval.py score

Output-level: factual support, clarity, platform suitability (1-5), variant hidden behind item ids.
Claim-level: supported / contradicted / not_found for a random sample of judge-extracted claims;
used to check each automatic judge (Cohen's kappa) and inter-rater agreement.
"""
import argparse
import csv
import html
import json
import random

from common import RES, content_of, docs_for, rjson, wjson

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["make", "score"])
ap.add_argument("--split", default="test")
ap.add_argument("--tag", default="main")
ap.add_argument("--docs", type=int, default=6)
ap.add_argument("--claims", type=int, default=60)
ap.add_argument("--seed", type=int, default=624)
args = ap.parse_args()
H = RES / "human"
LABELS = ["supported", "contradicted", "not_found"]


def kappa(a, b, cats):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def make():
    rng = random.Random(args.seed)
    docs = docs_for(args.split)
    by_cat = {}
    for d in docs:
        by_cat.setdefault(d["category"], []).append(d)
    chosen = []
    while len(chosen) < args.docs and any(by_cat.values()):
        for c in sorted(by_cat):
            if by_cat[c] and len(chosen) < args.docs:
                chosen.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    items, key, claim_pool = [], {}, []
    for d in chosen:
        for v in ("A", "B", "C"):
            run = rjson(RES / "runs" / args.tag / args.split / v / f"{d['id']}.json")
            if not run:
                continue
            items.append((d, v, run))
            ext = rjson(RES / "judge" / "_claims" / args.tag / args.split / v / f"{d['id']}.json") or {"claims": []}
            for i, c in enumerate(ext["claims"]):
                claim_pool.append((d, v, i, c))
    rng.shuffle(items)
    rows, cards = [], []
    for n, (d, v, run) in enumerate(items, 1):
        iid = f"O{n:02d}"
        key[iid] = {"doc_id": d["id"], "variant": v}
        rows.append({"item": iid, "doc_url": d["url"], "factual_support_1to5": "", "clarity_1to5": "",
                     "platform_fit_1to5": "", "notes": ""})
        cards.append(f"<section><h2>{iid}</h2><p>Source: <a href='{html.escape(d['url'])}'>{html.escape(d['doc']['title'])}</a></p>"
                     f"<pre>{html.escape(content_of(run) or '(empty output)')}</pre></section>")
    rng.shuffle(claim_pool)
    crow = []
    for n, (d, v, i, c) in enumerate(claim_pool[: args.claims], 1):
        cid = f"K{n:03d}"
        key[cid] = {"doc_id": d["id"], "variant": v, "claim_index": i}
        crow.append({"item": cid, "doc_url": d["url"], "claim": c, "label": "", "notes": ""})
    H.mkdir(parents=True, exist_ok=True)
    wjson(H / "key_DO_NOT_OPEN_UNTIL_DONE.json", key)
    for name, rs in (("outputs", rows), ("claims", crow)):
        with open(H / f"rater1_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()) if rs else ["item"])
            w.writeheader()
            w.writerows(rs)
    (H / "outputs_to_rate.html").write_text(
        "<!DOCTYPE html><meta charset=utf-8><style>body{font-family:system-ui;max-width:820px;margin:auto;padding:20px}"
        "pre{white-space:pre-wrap;background:#f4f4f5;padding:12px;border-radius:8px}</style>"
        "<h1>Rate each output (variant hidden)</h1><p>Open the source, then score 1-5: factual support, clarity, "
        "platform fit. Claims: label supported / contradicted / not_found against the source.</p>" + "".join(cards))
    print(f"{len(rows)} outputs and {len(crow)} claims -> {H}. Copy rater1_*.csv to rater2_*.csv for the second rater.")


def read(name):
    p = H / name
    return {r["item"]: r for r in csv.DictReader(open(p))} if p.exists() else {}


def score():
    key = json.loads((H / "key_DO_NOT_OPEN_UNTIL_DONE.json").read_text())
    r1o, r2o, r1c, r2c = (read(f"rater{i}_{n}.csv") for i, n in ((1, "outputs"), (2, "outputs"), (1, "claims"), (2, "claims")))
    res = {"outputs": {}, "claims": {}}
    # output ratings per variant (mean of available raters)
    for v in ("A", "B", "C"):
        agg = {"factual_support_1to5": [], "clarity_1to5": [], "platform_fit_1to5": []}
        for iid, k in key.items():
            if not iid.startswith("O") or k["variant"] != v:
                continue
            for r in (r1o.get(iid), r2o.get(iid)):
                for f in agg:
                    if r and r.get(f, "").strip():
                        agg[f].append(float(r[f]))
        res["outputs"][v] = {f: (sum(x) / len(x) if x else None) for f, x in agg.items()} | {"n": len(agg["clarity_1to5"])}
    # claim labels: inter-rater and judge agreement
    def lab(r):
        x = (r or {}).get("label", "").strip().lower().replace(" ", "_")
        return x if x in LABELS else None
    both = [(lab(r1c.get(c)), lab(r2c.get(c))) for c in key if c.startswith("K")]
    both = [(a, b) for a, b in both if a and b]
    res["claims"]["inter_rater_kappa"] = kappa([a for a, _ in both], [b for _, b in both], LABELS)
    res["claims"]["n_double_labelled"] = len(both)
    human = {}
    for c, k in key.items():
        if c.startswith("K"):
            h = lab(r1c.get(c)) or lab(r2c.get(c))
            if h:
                human[c] = (k, h)
    jdir = RES / "judge"
    for jd in sorted(p for p in jdir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        hs, js = [], []
        for c, (k, h) in human.items():
            jr = rjson(jd / args.tag / args.split / k["variant"] / f"{k['doc_id']}.json")
            if jr and k["claim_index"] < len(jr["claims"]):
                hs.append(h)
                js.append(jr["claims"][k["claim_index"]]["label"])
        res["claims"][f"kappa_human_vs_{jd.name}"] = kappa(hs, js, LABELS)
        res["claims"][f"accuracy_human_vs_{jd.name}"] = (sum(a == b for a, b in zip(hs, js)) / len(hs)) if hs else None
        res["claims"][f"n_{jd.name}"] = len(hs)
    # reference judge (Claude), kept separate from human raters
    cl = read("claude_claims.csv")
    if cl:
        ref = {c: lab(cl.get(c)) for c in key if c.startswith("K") and lab(cl.get(c))}
        res["claims"]["claude_reference_labels"] = {l: list(ref.values()).count(l) for l in LABELS}
        hb = [(h, ref[c]) for c, (k, h) in human.items() if c in ref]
        res["claims"]["kappa_human_vs_claude"] = kappa([a for a, _ in hb], [b for _, b in hb], LABELS)
        res["claims"]["accuracy_human_vs_claude"] = (sum(a == b for a, b in hb) / len(hb)) if hb else None
        res["claims"]["n_human_vs_claude"] = len(hb)
        for jd in sorted(p for p in jdir.iterdir() if p.is_dir() and not p.name.startswith("_")):
            cs, js = [], []
            for c, r in ref.items():
                k = key[c]
                jr = rjson(jd / args.tag / args.split / k["variant"] / f"{k['doc_id']}.json")
                if jr and k["claim_index"] < len(jr["claims"]) and jr["claims"][k["claim_index"]]["label"] in LABELS:
                    cs.append(r)
                    js.append(jr["claims"][k["claim_index"]]["label"])
            res["claims"][f"kappa_claude_vs_{jd.name}"] = kappa(cs, js, LABELS)
            res["claims"][f"accuracy_claude_vs_{jd.name}"] = (sum(a == b for a, b in zip(cs, js)) / len(cs)) if cs else None
            res["claims"][f"n_claude_vs_{jd.name}"] = len(cs)
    wjson(H / "scores.json", res)
    print(json.dumps(res, indent=2))


make() if args.cmd == "make" else score()
