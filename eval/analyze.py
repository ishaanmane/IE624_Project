"""Aggregate everything into results/summary/{summary.md, summary.json, *.png}.

  python eval/analyze.py --split test

Reports mean and 95% bootstrap CI per variant, paired differences (C-B, B-A, C-A) with a
paired bootstrap CI and Wilcoxon signed-rank p, per-category breakdown, cost, retrieval and
judge agreement. Failed jobs are counted (and count as 0 coverage) so deleting content is not rewarded.
"""
import argparse
import json
import random
import statistics

from common import RES, rjson, wjson

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--tag", default="main")
ap.add_argument("--boot", type=int, default=5000)
args = ap.parse_args()
V = ["A", "B", "C"]
NAMES = {"A": "A Full article", "B": "B RAG", "C": "C RAG + verify"}
OUT = RES / "summary" / args.tag / args.split
rng = random.Random(624)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def ci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (None, None)
    bs = sorted(mean([rng.choice(xs) for _ in xs]) for _ in range(args.boot))
    return bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]


def paired(a: dict, b: dict):
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    if len(keys) < 3:
        return None
    d = [b[k] - a[k] for k in keys]
    bs = sorted(mean([rng.choice(d) for _ in d]) for _ in range(args.boot))
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue) if any(x != 0 for x in d) else 1.0
    except Exception:
        p = None
    return {"n": len(keys), "mean_diff": mean(d), "ci": (bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]), "p": p}


def fmt(x, pct=False, nd=2):
    if x is None:
        return "–"
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


runs = {v: {} for v in V}
for v in V:
    for p in sorted((RES / "runs" / args.tag / args.split / v).glob("*.json")):
        r = json.loads(p.read_text())
        runs[v][r["doc_id"]] = r
judge_dirs = sorted(p for p in (RES / "judge").glob("*") if p.is_dir() and not p.name.startswith("_")) \
    if (RES / "judge").exists() else []
judges = {}
for jd in judge_dirs:
    jj = {v: {} for v in V}
    for v in V:
        for p in sorted((jd / args.tag / args.split / v).glob("*.json")):
            r = json.loads(p.read_text())
            jj[v][r["doc_id"]] = r
    if any(jj[v] for v in V):
        judges[jd.name] = jj

S = {"split": args.split, "tag": args.tag, "n_docs": {v: len(runs[v]) for v in V}, "variants": {}, "paired": {},
     "by_category": {}, "judge_agreement": {}}
md = [f"# Results ({args.split} split, tag `{args.tag}`)\n"]

# ------------------------------------------------------------------ cost / process metrics
cost_rows = []
for v in V:
    rs = list(runs[v].values())
    if not rs:
        continue
    ok = [r for r in rs if not r.get("error")]
    m = {
        "docs": len(rs),
        "failed_jobs": len(rs) - len(ok),
        "latency_s": mean([r["wall_seconds"] for r in ok]),
        "latency_ci": ci([r["wall_seconds"] for r in ok]),
        "llm_calls": mean([r["llm"]["total"]["calls"] for r in ok]),
        "prompt_tokens": mean([r["llm"]["total"]["prompt_tokens"] for r in ok]),
        "completion_tokens": mean([r["llm"]["total"]["completion_tokens"] for r in ok]),
        "schema_failures": sum(r["llm"]["total"]["schema_failures"] for r in rs),
        "revision_rounds": mean([r["revision_rounds"] for r in ok]),
        "claims_accepted": mean([len(r["accepted"]) for r in ok]),
        "claims_flagged": mean([len(r["flagged"]) for r in ok]),
        "surface_clean": mean([1.0 if (r.get("surface") or {}).get("ok") else 0.0 for r in ok]),
        "untraced_numbers": mean([(r.get("surface") or {}).get("untraced_numbers", 0) for r in ok]),
        "peak_vram_mb": max([r["peak_vram_mb"] for r in ok if r.get("peak_vram_mb")] or [0]) or None,
        "truncated_inputs": sum(1 for r in rs if r.get("truncated")),
        "first_pass_supported_rate": mean([r["first_round_supported"] / r["claims_draft_n"]
                                           for r in ok if v == "C" and r.get("claims_draft_n")]) if v == "C" else None,
    }
    S["variants"].setdefault(v, {})["process"] = m
    cost_rows.append(f"| {NAMES[v]} | {m['docs']} | {m['failed_jobs']} | {fmt(m['latency_s'], nd=1)} | {fmt(m['llm_calls'], nd=1)} | "
                     f"{fmt(m['prompt_tokens'], nd=0)} | {fmt(m['completion_tokens'], nd=0)} | {fmt(m['revision_rounds'])} | "
                     f"{fmt(m['claims_accepted'], nd=1)} | {fmt(m['claims_flagged'], nd=1)} | {fmt(m['surface_clean'], True)} | "
                     f"{m['schema_failures']} | {m['peak_vram_mb'] or '–'} |")
md.append("## Cost and process\n")
md.append("| Variant | Docs | Failed | Latency s | LLM calls | Prompt tok | Output tok | Revision rounds | Claims kept | "
          "Claims flagged | Numbers traced to claims | Schema retries | Peak VRAM MB |")
md.append("|" + "---|" * 13)
md += cost_rows

# ------------------------------------------------------------------ quality metrics per judge
METRICS = [("faithfulness", "Faithfulness (supported / all claims)", True),
           ("unsupported", "Unsupported claims per output", False),
           ("citation_correct", "Citation correctness", True),
           ("coverage", "Key-point coverage", True),
           ("number_traceability", "Numbers found in source", True),
           ("n_claims", "Claims per output", False)]


def metric(r, k):
    if k == "unsupported":
        return None if r["failed"] else r["contradicted"] + r["not_found"]
    if k == "coverage" and r["failed"]:
        return 0.0
    return r.get(k)


for jn, jj in judges.items():
    md.append(f"\n## Quality, judge `{jn}`\n")
    md.append("| Metric | " + " | ".join(NAMES[v] for v in V) + " |")
    md.append("|---|" + "---|" * len(V))
    for k, label, pct in METRICS:
        cells = []
        for v in V:
            xs = [metric(r, k) for r in jj[v].values()]
            m, (lo, hi) = mean(xs), ci(xs)
            S["variants"].setdefault(v, {}).setdefault(jn, {})[k] = {"mean": m, "ci": (lo, hi), "n": len([x for x in xs if x is not None])}
            cells.append(f"{fmt(m, pct)} [{fmt(lo, pct)}, {fmt(hi, pct)}]" if m is not None else "–")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("\nPaired differences (same documents), mean [95% CI], Wilcoxon p:\n")
    md.append("| Metric | B − A | C − B | C − A |")
    md.append("|---|---|---|---|")
    for k, label, pct in METRICS[:5]:
        cells = []
        for a, b in (("A", "B"), ("B", "C"), ("A", "C")):
            pa = {d: metric(r, k) for d, r in jj[a].items()}
            pb = {d: metric(r, k) for d, r in jj[b].items()}
            res = paired(pa, pb)
            S["paired"].setdefault(jn, {}).setdefault(k, {})[f"{b}-{a}"] = res
            cells.append(f"{fmt(res['mean_diff'], pct)} [{fmt(res['ci'][0], pct)}, {fmt(res['ci'][1], pct)}] p={fmt(res['p'], nd=3)}"
                         if res else "–")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    cats = sorted({r["category"] for v in V for r in jj[v].values()})
    md.append("\nBy category (faithfulness / coverage):\n")
    md.append("| Category | " + " | ".join(NAMES[v] for v in V) + " |")
    md.append("|---|" + "---|" * len(V))
    for c in cats:
        cells = []
        for v in V:
            rs = [r for r in jj[v].values() if r["category"] == c]
            f_, cv = mean([metric(r, "faithfulness") for r in rs]), mean([metric(r, "coverage") for r in rs])
            S["by_category"].setdefault(jn, {}).setdefault(c, {})[v] = {"faithfulness": f_, "coverage": cv, "n": len(rs)}
            cells.append(f"{fmt(f_, True)} / {fmt(cv, True)}")
        md.append(f"| {c} | " + " | ".join(cells) + " |")

# ------------------------------------------------------------------ judge agreement (same extracted claims)
names = list(judges)
if len(names) >= 2:
    a, b = names[0], names[1]
    la, lb = [], []
    for v in V:
        for d, ra in judges[a][v].items():
            rb = judges[b][v].get(d)
            if rb and len(ra["claims"]) == len(rb["claims"]):
                la += [c["label"] for c in ra["claims"]]
                lb += [c["label"] for c in rb["claims"]]
    cats = ["supported", "contradicted", "not_found"]
    n = len(la)
    if n:
        po = sum(x == y for x, y in zip(la, lb)) / n
        pe = sum((la.count(c) / n) * (lb.count(c) / n) for c in cats)
        k = (po - pe) / (1 - pe) if pe < 1 else 1.0
        S["judge_agreement"] = {"judges": [a, b], "n_claims": n, "agreement": po, "cohen_kappa": k}
        md.append(f"\n## Judge agreement\n\n`{a}` vs `{b}` on {n} identical claims: raw agreement {fmt(po, True)}, "
                  f"Cohen's kappa {fmt(k)}.\n")

# ------------------------------------------------------------------ retrieval + human
ret = rjson(RES / "retrieval" / args.tag / f"{args.split}.json")
if ret:
    S["retrieval"] = ret["summary"]
    md.append("\n## Retrieval (annotated key points as queries)\n")
    ks = [k for k in ret["summary"]["hybrid"] if k.startswith("recall@")]
    md.append("| Mode | MRR | " + " | ".join(ks) + " | Queries |")
    md.append("|---|---|" + "---|" * len(ks) + "---|")
    for mode in ("bm25", "dense", "hybrid"):
        s = ret["summary"][mode]
        md.append(f"| {mode} | {fmt(s['mrr'])} | " + " | ".join(fmt(s[k], True) for k in ks) + f" | {s['n_queries']} |")
    for v in ("B", "C"):
        s = ret["summary"].get(f"pack_{v}", {})
        if s.get("pack_recall") is not None:
            md.append(f"\nEvidence pack recall ({v}): {fmt(s['pack_recall'], True)} of annotated evidence paragraphs "
                      f"over {s['n_docs']} documents.")
hum = rjson(RES / "human" / "scores.json")
if hum:
    S["human"] = hum
    md.append("\n## Human ratings (blinded subset)\n")
    md.append("| Variant | Factual support | Clarity | Platform fit | Ratings |")
    md.append("|---|---|---|---|---|")
    for v in V:
        h = hum["outputs"].get(v, {})
        md.append(f"| {NAMES[v]} | {fmt(h.get('factual_support_1to5'))} | {fmt(h.get('clarity_1to5'))} | "
                  f"{fmt(h.get('platform_fit_1to5'))} | {h.get('n', 0)} |")
    md.append("\nClaim-level agreement: " + ", ".join(f"{k} = {fmt(v) if isinstance(v, float) else v}"
                                                      for k, v in hum["claims"].items()))

# ------------------------------------------------------------------ figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    COL = {"A": "#94a3b8", "B": "#38bdf8", "C": "#0f766e"}
    for jn in judges:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, (k, label, pct) in zip(axes, [METRICS[0], METRICS[3], METRICS[2]]):
            ms, lo, hi = [], [], []
            for v in V:
                s = S["variants"].get(v, {}).get(jn, {}).get(k, {})
                m = s.get("mean") or 0
                l, h = s.get("ci", (None, None))
                ms.append(m * 100)
                lo.append((m - (l if l is not None else m)) * 100)
                hi.append(((h if h is not None else m) - m) * 100)
            ax.bar(V, ms, yerr=[lo, hi], color=[COL[v] for v in V], capsize=4)
            ax.set_title(label, fontsize=10)
            ax.set_ylim(0, 105)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"Judge: {jn}  (95% bootstrap CI)", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"quality_{jn}.png", dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    jn0 = names[0] if names else None
    for v in V:
        p = S["variants"].get(v, {}).get("process", {})
        f_ = S["variants"].get(v, {}).get(jn0, {}).get("faithfulness", {}).get("mean") if jn0 else None
        if p and f_ is not None:
            ax.scatter(p["latency_s"], f_ * 100, s=120, color=COL[v], label=NAMES[v])
    ax.set_xlabel("Mean latency per document (s)")
    ax.set_ylabel("Faithfulness (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "cost_vs_faithfulness.png", dpi=180)
    plt.close(fig)
except Exception as e:  # figures are optional
    md.append(f"\n(figures skipped: {e})")

OUT.mkdir(parents=True, exist_ok=True)
wjson(OUT / "summary.json", S)
(OUT / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"\n-> {OUT}")
