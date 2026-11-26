"""Deterministic rule-based stand-in for the LLM (provider: mock).

Used by tests and `--mock` dry runs on machines without a GPU. It makes realistic mistakes on
purpose so the verification loop has something to catch: the drafted claims include one claim
with an altered number and one with a wrong evidence id.
"""
from __future__ import annotations

import re

from .numbers import find_numbers

SENT = re.compile(r"(?<=[.!?])\s+")
W = re.compile(r"[a-z0-9]+")


def _words(t: str) -> set[str]:
    return {w for w in W.findall(t.lower()) if len(w) > 3}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT.split(text) if 8 <= len(s.split()) <= 45]


def _overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(len(wa), 1)


def _bump(sentence: str) -> str:
    nums = find_numbers(sentence)
    if not nums:
        return sentence
    n = nums[0]
    new = n.raw.replace(n.raw.split("%")[0].split(" ")[0].replace(",", ""),
                        str(int(n.value) + 7) if n.kind != "plain" or n.value < 1e6 else str(int(n.value // 1e9) + 7))
    return sentence.replace(n.raw, new, 1)


def mock_response(role: str, ctx: dict, model_cls) -> dict:
    if role == "planner":
        hs = [h for h in ctx.get("headings", []) if h.lower() not in ("front matter",)][:3]
        t = ctx.get("title", "the article")
        return {"topic": f"An article about {t}", "angle": "It changes how practitioners build systems.",
                "questions": [f"What is the main contribution of {t}?", "How does the method work?",
                              "What are the key quantitative results and numbers?",
                              "How does it compare with previous approaches?",
                              "What are the limitations?"] + [f"What does the section {h} say?" for h in hs][:1]}

    if role == "writer.claims":
        items = ctx["items"]
        cands = []
        for eid, _, text in items:
            for s in _sentences(text):
                score = 2 * len(find_numbers(s)) + (1 if re.search(r"\b(we|propose|introduce|show)\b", s, re.I) else 0)
                cands.append((score, eid, s))
        cands.sort(key=lambda x: -x[0])
        picked = []
        for score, eid, s in cands:
            if all(_overlap(s, p[2]) < 0.6 for p in picked):
                picked.append((score, eid, s))
            if len(picked) >= min(ctx.get("n_max", 6), 6):
                break
        claims = []
        kinds = ["contribution", "method", "result", "result", "comparison", "limitation"]
        for i, (_, eid, s) in enumerate(picked):
            text, ev = s, [eid]
            if i == 2 and find_numbers(s):
                text = _bump(s)  # injected error: wrong number
            if i == 3 and len(items) > 1:
                ev = [next(e for e, _, _ in items if e != eid)]  # injected error: wrong citation
            claims.append({"id": f"C{i + 1}", "kind": kinds[i % len(kinds)], "text": text, "evidence": ev,
                           "quote": s})
        return {"claims": claims}

    if role == "verifier":
        claim, items = ctx["claim"], ctx["items"]
        ev = " ".join(t for _, _, t in items)
        ev_nums = find_numbers(ev)
        nums_ok = all(any(abs(e.value - n.value) < 1e-6 for e in ev_nums) for n in find_numbers(claim["text"]))
        ov = _overlap(claim["text"], ev)
        ok = nums_ok and ov > 0.7
        return {"label": "supported" if ok else ("contradicted" if not nums_ok else "insufficient"),
                "entity_ok": ov > 0.5, "numbers_ok": nums_ok, "qualifiers_ok": True,
                "problem": "" if ok else "evidence does not state this"}

    if role == "reviser":
        claim, items = ctx["claim"], ctx["items"]
        best = None
        for eid, _, text in items:
            for s in _sentences(text):
                sc = _overlap(claim["text"], s)
                if best is None or sc > best[0]:
                    best = (sc, eid, s)
        if not best or best[0] < 0.3:
            return {"drop": True, "text": "", "evidence": [], "quote": ""}
        return {"drop": False, "text": best[2], "evidence": [best[1]], "quote": best[2]}

    if role in ("writer.script", "writer.fix"):
        claims = ctx["claims"]
        if role == "writer.fix":
            sc = ctx["script"]
            for s in sc["scenes"]:
                s["narration"] = s["narration"].replace(";", ".")
            return sc
        scenes = [{"kind": "hook", "narration": f"What did this work actually show? {claims[0]['text']}",
                   "headline": "What did they find?", "bullets": [], "stat_value": "", "stat_label": "",
                   "claim_ids": [claims[0]["id"]]}]
        for c in claims[1:5]:
            nums = find_numbers(c["text"])
            if nums:
                scenes.append({"kind": "stat", "narration": c["text"], "headline": "The key number",
                               "bullets": [], "stat_value": nums[0].raw, "stat_label": "reported result",
                               "claim_ids": [c["id"]]})
            else:
                scenes.append({"kind": "quote", "narration": c["text"], "headline": "In their words",
                               "bullets": [], "stat_value": "", "stat_label": "", "claim_ids": [c["id"]]})
        scenes.append({"kind": "outro", "narration": "That is the short version. Source in the description.",
                       "headline": "Read the source", "bullets": [], "stat_value": "", "stat_label": "",
                       "claim_ids": []})
        return {"title": "What this research found", "scenes": scenes}

    if role == "surface.check":
        ctext = " ".join(c["text"] for c in ctx["claims"])
        bad = [str(n.raw) for n in find_numbers(ctx["text"]) if not any(abs(n.value - m.value) < 1e-6 for m in find_numbers(ctext))]
        return {"supported": not bad, "unsupported_parts": bad[:3]}

    if role == "writer.posts":
        claims = ctx["claims"]
        body = " ".join(c["text"] for c in claims[:4])
        return {"youtube_title": "What this research found #Shorts",
                "youtube_description": claims[0]["text"],
                "instagram_caption": "Here is what the paper found.\n" + claims[0]["text"],
                "hashtags": ["#AI", "#MachineLearning", "#Research"],
                "linkedin_post": f"A quick summary. {body} What do you think?"}

    if role == "judge.extract":
        return {"claims": [s for s in _sentences(ctx["content"].replace("\n", ". ")) if find_numbers(s) or len(s.split()) > 9]}

    if role in ("judge.label", "judge.cite"):
        out = []
        for i, (claim, ev) in enumerate(ctx["pairs"]):
            nums_ok = all(any(abs(e.value - n.value) < 1e-6 for e in find_numbers(ev)) for n in find_numbers(claim))
            ov = _overlap(claim, ev)
            lab = "supported" if nums_ok and ov > 0.6 else ("contradicted" if not nums_ok else "not_found")
            out.append({"index": i, "label": lab, "paragraphs": ctx.get("pids", [])[:1], "reason": "mock"})
        return {"judgements": out}

    if role == "judge.cover":
        return {"items": [{"index": i, "covered": "yes" if _overlap(k, ctx["content"]) > 0.6 else
                           ("partial" if _overlap(k, ctx["content"]) > 0.3 else "no")}
                          for i, k in enumerate(ctx["key_points"])]}

    if role == "annotate":
        paras = ctx["paragraphs"]
        kps = []
        for p in paras:
            ss = _sentences(p["text"])
            if ss:
                kps.append({"text": ss[0], "paragraphs": [p["pid"]]})
            if len(kps) == 5:
                break
        return {"key_points": kps}

    raise ValueError(f"mock has no rule for role {role}")
