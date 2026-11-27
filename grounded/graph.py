"""LangGraph workflow with a bounded evidence-and-revision loop.

Variants (same model, prompts and decoding for all three):
  A  full article in context -> claims -> script/posts             (no retrieval, no verification)
  B  plan -> retrieve -> claims -> script/posts                     (RAG, no verification)
  C  B + verify claims (code + LLM) -> revise/retrieve (<= 2 rounds) -> script/posts
     -> surface check -> one targeted fix if needed                 (RAG + verification)

        prepare ──(A)──────────────────────────► draft ─► settle ─► write ─► surface ─► END
           │                                       ▲          ▲                 │
           └─(B,C)─► plan ─► retrieve ─────────────┘          │                 │(C, issues, budget left)
                                                   draft ─(C)─► verify ─┬─► settle    fix ◄┘
                                                                ▲       │(failures & round < max)
                                                                └─ revise ◄┘

The controller's choice of action per failing claim (re-cite, retrieve more, narrow, drop)
is driven by the verification feedback. That feedback-driven choice is the agentic part.
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from . import agents, skills
from .checks import check_claim, check_surface
from .chunk import chunk_document, location_of_chunk
from .embed import Embedder
from .extract import location, ntokens
from .llm import LLM, LLMError
from .log import NullLog, RunLog
from .numbers import find_numbers
from .prompts import PROMPT_VERSION
from .retrieve import DocIndex, gather_evidence
from .surface import link_claims, llm_check, normalize, sanitize


class S(TypedDict, total=False):
    variant: str
    doc: dict
    units: dict          # id -> {"text", "loc", "pids"}
    seen: list           # evidence ids shown to the writer so far
    truncated: bool
    plan: dict
    hits: dict
    claims: list
    verdicts: dict       # claim id -> verdict record
    pending: list        # claim ids awaiting verification
    round: int
    rounds_log: list
    accepted: list
    flagged: list
    script: dict
    posts: dict
    surface: dict
    surface_round: int
    surface_llm: list
    sanitized: list
    formatting: list
    timings: dict
    error: str


class Pipeline:
    def __init__(self, cfg: dict, log: RunLog | None = None, llm: LLM | None = None,
                 embedder: Embedder | None = None):
        self.cfg = cfg
        self.log = log or NullLog()
        self.llm = llm or LLM(cfg["llm"], self.log)
        self.embedder = embedder or Embedder(cfg["embed"])
        self.index: DocIndex | None = None
        self.graph = self._build()

    # ------------------------------------------------------------------ helpers
    def _timed(self, name, fn):
        def wrapper(state: S) -> dict:
            t0 = time.time()
            out = fn(state) or {}
            tm = dict(state.get("timings", {}))
            tm[name] = round(tm.get(name, 0.0) + time.time() - t0, 3)
            out["timings"] = tm
            self.log.event("node", node=name, seconds=tm[name])
            return out
        return wrapper

    def _items(self, state: S, ids: list[str]) -> list[tuple[str, str, str]]:
        u = state["units"]
        return [(i, u[i]["loc"], u[i]["text"]) for i in ids if i in u]

    # ------------------------------------------------------------------ nodes
    def n_prepare(self, s: S) -> dict:
        doc, v, rc = s["doc"], s["variant"], self.cfg["retrieval"]
        if v == "A":
            budget = self.cfg["pipeline"]["full_article_max_tokens"]
            units, used, truncated = {}, 0, False
            for p in doc["paragraphs"]:
                t = ntokens(p["text"])
                if used + t > budget:
                    truncated = True
                    break
                units[p["pid"]] = {"text": p["text"], "loc": location(doc, p["pid"]), "pids": [p["pid"]]}
                used += t
            self.log.event("prepare", variant=v, units=len(units), tokens=used, truncated=truncated)
            return {"units": units, "seen": list(units), "truncated": truncated, "round": 0, "surface_round": 0}
        chunks = chunk_document(doc, rc["chunk_tokens"], rc["min_chunk_tokens"])
        self.index = DocIndex(chunks, self.embedder, rc["mode"], rc["rrf_k"])
        units = {c["eid"]: {"text": c["text"], "loc": location_of_chunk(c), "pids": c["pids"]} for c in chunks}
        self.log.event("prepare", variant=v, chunks=len(chunks), mode=rc["mode"],
                       mean_tokens=round(sum(c["n_tokens"] for c in chunks) / max(len(chunks), 1)))
        return {"units": units, "seen": [], "truncated": False, "round": 0, "surface_round": 0}

    def n_plan(self, s: S) -> dict:
        doc = s["doc"]
        lead, n = [], 0
        for p in doc["paragraphs"][:6]:
            lead.append(p["text"])
            n += ntokens(p["text"])
            if n > 350:
                break
        heads = list(dict.fromkeys(p["section"] for p in doc["paragraphs"]))
        pl = agents.plan(self.llm, doc["title"], " ".join(lead)[:2500], heads)
        self.log.event("plan", **pl)
        return {"plan": pl}

    def n_retrieve(self, s: S) -> dict:
        rc = self.cfg["retrieval"]
        ids, hits = gather_evidence(self.index, s["plan"]["questions"], rc["top_k"], rc["max_evidence"])
        self.log.event("retrieve", evidence=ids, hits=hits)
        return {"seen": ids, "hits": hits}

    def n_draft(self, s: S) -> dict:
        pc = self.cfg["pipeline"]
        claims = agents.draft_claims(self.llm, s["doc"]["title"], self._items(s, s["seen"]),
                                     pc["min_claims"], pc["max_claims"])
        self.log.event("draft", claims=claims)
        return {"claims": claims, "pending": [c["id"] for c in claims], "verdicts": {}, "rounds_log": []}

    def n_verify(self, s: S) -> dict:
        seen = {i: s["units"][i]["text"] for i in s["seen"] if i in s["units"]}
        doc_nums = [n for u in s["units"].values() for n in find_numbers(u["text"])]
        verdicts = dict(s.get("verdicts", {}))
        by_id = {c["id"]: c for c in s["claims"]}
        for cid in s.get("pending", []):
            c = by_id[cid]
            code = check_claim(c, seen, doc_nums)
            rec = {"round": s.get("round", 0), "code": code}
            hard_number = any("does not appear" in i or "percentage-point" in i for i in code["issues"])
            if hard_number:
                # deterministic failure: no need to spend an LLM call
                rec["llm"] = None
                rec["label"] = "contradicted" if "percentage-point" in " ".join(code["issues"]) else "insufficient"
                rec["problem"] = "; ".join(code["issues"])
            else:
                items = self._items(s, [e for e in c["evidence"] if e in seen]) or self._items(s, s["seen"][:3])
                try:
                    v = agents.verify(self.llm, c, items, code["issues"] + code["notes"])
                except LLMError as e:  # one bad call must not sink the run: treat as unverified
                    self.log.event("verifier_failed", claim=cid, error=str(e)[:300])
                    v = {"label": "insufficient", "entity_ok": False, "numbers_ok": False, "qualifiers_ok": False,
                         "problem": "verifier produced no valid answer"}
                rec["llm"] = v
                label = v["label"]
                if label == "supported" and not code["ok"]:
                    label = "insufficient"  # code failure (e.g. quote not found, wrong citation) blocks acceptance
                rec["label"] = label
                rec["problem"] = "; ".join(code["issues"] + ([v["problem"]] if v["problem"] else []))
            rec["action"] = code["action"] or ("narrow" if rec["label"] == "contradicted" else
                                               "retrieve" if rec["label"] == "insufficient" else None)
            verdicts[cid] = rec
        rl = list(s.get("rounds_log", []))
        rl.append({"round": s.get("round", 0), "verified": list(s.get("pending", [])),
                   "labels": {k: verdicts[k]["label"] for k in s.get("pending", [])}})
        self.log.event("verify", round=s.get("round", 0), verdicts={k: verdicts[k] for k in s.get("pending", [])})
        return {"verdicts": verdicts, "pending": [], "rounds_log": rl}

    def route_after_verify(self, s: S) -> str:
        failing = [c for c in s["claims"] if s["verdicts"].get(c["id"], {}).get("label") != "supported"]
        if failing and s.get("round", 0) < self.cfg["pipeline"]["max_revisions"]:
            return "revise"
        return "settle"

    def n_revise(self, s: S) -> dict:
        rc = self.cfg["retrieval"]
        rnd = s.get("round", 0) + 1
        seen = list(s["seen"])
        claims, pending, actions = [], [], []
        for c in s["claims"]:
            v = s["verdicts"].get(c["id"], {})
            if v.get("label") == "supported":
                claims.append(c)
                continue
            action = v.get("action") or "retrieve"
            query = c["text"]
            new = [ch["eid"] for ch in self.index.search(query, rc["revise_top_k"])]
            added = [e for e in new if e not in seen]
            seen.extend(added)
            ids = list(dict.fromkeys([e for e in c["evidence"] if e in s["units"]] + new))
            try:
                rev = agents.revise(self.llm, c, v.get("problem", ""), action, self._items(s, ids))
            except LLMError as e:  # keep the claim failing; it is flagged if it stays unresolved
                self.log.event("reviser_failed", claim=c["id"], error=str(e)[:300])
                claims.append(c)
                actions.append({"claim": c["id"], "action": action, "query": query, "added": added,
                                "drop": False, "before": c["text"], "after": c["text"], "failed": True})
                continue
            actions.append({"claim": c["id"], "action": action, "query": query, "added": added,
                            "drop": rev["drop"], "before": c["text"], "after": rev["text"]})
            if rev["drop"] or not rev["text"].strip():
                continue  # dropped by the reviser; recorded in actions and verdicts
            nc = {**c, "text": rev["text"], "evidence": rev["evidence"] or ids[:1], "quote": rev["quote"],
                  "revised": c.get("revised", 0) + 1}
            claims.append(nc)
            pending.append(c["id"])
        dropped = [a["claim"] for a in actions if a["drop"] or not a["after"].strip()]
        verdicts = dict(s["verdicts"])
        for d in dropped:
            verdicts[d] = {**verdicts[d], "label": "dropped", "dropped_round": rnd}
        flagged = list(s.get("flagged", [])) + [
            {"claim": next(x for x in s["claims"] if x["id"] == d), "reason": "dropped by reviser",
             "verdict": s["verdicts"].get(d)} for d in dropped]
        rl = list(s.get("rounds_log", []))
        rl.append({"round": rnd, "actions": actions})
        self.log.event("revise", round=rnd, actions=actions)
        return {"claims": claims, "pending": pending, "round": rnd, "seen": seen, "verdicts": verdicts,
                "flagged": flagged, "rounds_log": rl}

    def n_settle(self, s: S) -> dict:
        if s["variant"] != "C":
            return {"accepted": list(s["claims"]), "flagged": []}
        acc, flag = [], list(s.get("flagged", []))
        for c in s["claims"]:
            v = s["verdicts"].get(c["id"], {})
            if v.get("label") == "supported":
                acc.append(c)
            else:
                flag.append({"claim": c, "reason": f"unresolved after {s.get('round', 0)} revision round(s)",
                             "verdict": v})
                if self.cfg["pipeline"]["on_unresolved"] == "keep_flagged":
                    acc.append({**c, "flagged": True})
        self.log.event("settle", accepted=[c["id"] for c in acc], flagged=[f["claim"]["id"] for f in flag])
        return {"accepted": acc, "flagged": flag}

    def n_write(self, s: S) -> dict:
        if not s["accepted"]:
            return {"error": "no accepted claims", "script": {"title": s["doc"]["title"], "scenes": []},
                    "posts": None}
        words = tuple(self.cfg["pipeline"]["narration_words"])
        sk = self.cfg["pipeline"].get("writer_skill")
        script = agents.write_script(self.llm, s["doc"]["title"], s["accepted"], words, s["doc"]["source"], sk)
        posts = agents.write_posts(self.llm, s["doc"]["title"], s["accepted"], s["doc"]["source"], sk)
        fmt = normalize(script)  # formatting only, same for A, B and C
        if s["variant"] == "C":
            link_claims(script, s["accepted"])
        self.log.event("write", script=script, posts=posts, formatting=fmt, skill=sk,
                       skill_sha=skills.fingerprint(sk))
        return {"script": script, "posts": posts, "formatting": fmt}

    def n_surface(self, s: S) -> dict:
        words = tuple(self.cfg["pipeline"]["narration_words"])
        res = check_surface(s["script"], s.get("posts"), s["accepted"], words)
        llm_issues = []
        if s["variant"] == "C":
            llm_issues = llm_check(self.llm, s["script"], s.get("posts"), s["accepted"])
            for x in llm_issues:
                res["hard_issues"].append(f"{x['where']} states something not in the claims: "
                                          + "; ".join(f"'{p}'" for p in x["parts"]))
            res["issues"] = res["hard_issues"] + res["style_issues"]
            res["ok"] = not res["hard_issues"]
            res["clean"] = res["ok"] and not res["style_issues"]
        res["llm_flagged_parts"] = sum(len(x["parts"]) for x in llm_issues)
        self.log.event("surface", round=s.get("surface_round", 0), **res)
        return {"surface": {**res, "round": s.get("surface_round", 0)}, "surface_llm": llm_issues}

    def route_after_surface(self, s: S) -> str:
        if s["variant"] != "C":
            return END
        if not s["surface"]["clean"] and s.get("surface_round", 0) < self.cfg["pipeline"]["surface_fix_rounds"]:
            return "fix"
        if not s["surface"]["ok"] and not s.get("sanitized"):
            return "sanitize"
        return END

    def n_sanitize(self, s: S) -> dict:
        script = {**s["script"], "scenes": [dict(x) for x in s["script"]["scenes"]]}
        posts = dict(s["posts"]) if s.get("posts") else None
        edits = sanitize(script, posts, s["accepted"], s.get("surface_llm", []))
        link_claims(script, s["accepted"])
        words = tuple(self.cfg["pipeline"]["narration_words"])
        res = check_surface(script, posts, s["accepted"], words)
        res["sanitized"] = edits
        res["before_sanitize"] = s["surface"]["hard_issues"]
        self.log.event("sanitize", edits=edits, after=res)
        return {"script": script, "posts": posts, "sanitized": edits or ["nothing removed"],
                "surface": {**res, "round": s.get("surface_round", 0)}}

    def n_fix(self, s: S) -> dict:
        words = tuple(self.cfg["pipeline"]["narration_words"])
        issues = s["surface"]["issues"]
        sk = self.cfg["pipeline"].get("writer_skill")
        script = agents.fix_script(self.llm, s["script"], issues, s["accepted"], words, sk)
        link_claims(script, s["accepted"])
        posts = s.get("posts")
        if any(k in " ".join(issues) for k in ("youtube", "instagram", "linkedin")):
            posts = agents.write_posts(self.llm, s["doc"]["title"], s["accepted"], s["doc"]["source"], sk)
        self.log.event("fix", issues=issues)
        return {"script": script, "posts": posts, "surface_round": s.get("surface_round", 0) + 1}

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(S)
        nodes = {"prepare": self.n_prepare, "plan": self.n_plan, "retrieve": self.n_retrieve,
                 "draft": self.n_draft, "verify": self.n_verify, "revise": self.n_revise,
                 "settle": self.n_settle, "write": self.n_write, "surface": self.n_surface, "fix": self.n_fix,
                 "sanitize": self.n_sanitize}
        for k, fn in nodes.items():
            g.add_node(k, self._timed(k, fn))
        g.set_entry_point("prepare")
        g.add_conditional_edges("prepare", lambda s: "draft" if s["variant"] == "A" else "plan",
                                {"draft": "draft", "plan": "plan"})
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "draft")
        g.add_conditional_edges("draft", lambda s: "verify" if s["variant"] == "C" else "settle",
                                {"verify": "verify", "settle": "settle"})
        g.add_conditional_edges("verify", self.route_after_verify, {"revise": "revise", "settle": "settle"})
        g.add_edge("revise", "verify")
        g.add_edge("settle", "write")
        g.add_conditional_edges("write", lambda s: END if s.get("error") else "surface",
                                {END: END, "surface": "surface"})
        g.add_conditional_edges("surface", self.route_after_surface, {"fix": "fix", "sanitize": "sanitize", END: END})
        g.add_edge("fix", "surface")
        g.add_edge("sanitize", END)
        return g.compile()

    # ------------------------------------------------------------------ run
    def run(self, doc: dict, variant: str, on_step=None) -> dict:
        assert variant in ("A", "B", "C"), variant
        t0 = time.time()
        init: S = {"variant": variant, "doc": doc, "timings": {}}
        self.log.event("start", variant=variant, doc_id=doc["doc_id"], title=doc["title"],
                       prompt_version=PROMPT_VERSION, llm=self.llm.name, embed=self.embedder.name)
        state: dict[str, Any] = dict(init)
        try:
            for step in self.graph.stream(init, stream_mode="updates", config={"recursion_limit": 60}):
                for node, upd in step.items():
                    state.update(upd or {})
                    if on_step:
                        on_step(node, state)
        except Exception as e:  # failed jobs are recorded, not hidden
            state["error"] = f"{type(e).__name__}: {e}"
            self.log.event("error", error=state["error"])
        state["seconds"] = round(time.time() - t0, 2)
        return state


def summarize(state: dict, llm: LLM) -> dict:
    """Compact record of a run, used by the evaluation and the preview."""
    verdicts = state.get("verdicts", {})
    labels = [v.get("label") for v in verdicts.values()]
    return {
        "variant": state.get("variant"),
        "doc_id": state.get("doc", {}).get("doc_id"),
        "title": state.get("doc", {}).get("title"),
        "source": state.get("doc", {}).get("source"),
        "prompt_version": PROMPT_VERSION,
        "error": state.get("error"),
        "truncated": state.get("truncated", False),
        "plan": state.get("plan"),
        "evidence": state.get("seen", []),
        "evidence_pids": sorted({p for e in state.get("seen", []) for p in state.get("units", {}).get(e, {}).get("pids", [])},
                                key=lambda x: int(x[1:])),
        "claims_draft_n": len(state.get("rounds_log", [{}])[0].get("verified", [])) if state.get("rounds_log") else len(state.get("claims", [])),
        "accepted": state.get("accepted", []),
        "flagged": state.get("flagged", []),
        "verdict_labels": {k: v.get("label") for k, v in verdicts.items()},
        "first_round_supported": sum(1 for r in state.get("rounds_log", [])[:1] for l in r.get("labels", {}).values() if l == "supported"),
        "revision_rounds": state.get("round", 0),
        "rounds_log": state.get("rounds_log", []),
        "script": state.get("script"),
        "posts": state.get("posts"),
        "surface": state.get("surface"),
        "surface_fix_rounds": state.get("surface_round", 0),
        "surface_llm_flags": state.get("surface_llm", []),
        "sanitized": state.get("sanitized", []),
        "formatting": state.get("formatting", []),
        "timings": state.get("timings", {}),
        "seconds": state.get("seconds"),
        "llm": llm.totals(),
        "units": {k: {"loc": v["loc"], "pids": v["pids"], "text": v["text"]}
                  for k, v in state.get("units", {}).items() if k in set(state.get("seen", []))},
        "labels_count": {l: labels.count(l) for l in set(labels)},
    }
