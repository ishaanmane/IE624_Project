"""The three LLM roles (planner, writer, verifier) plus the reviser.

All roles share one local model (Qwen3-4B by default), called sequentially.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from . import prompts as P
from . import skills
from .llm import LLM
from .schemas import Claim, ClaimSet, Plan, Posts, Revision, Script, Verdict


def source_name(url: str) -> str:
    host = urlparse(url).netloc.replace("www.", "")
    return host or "uploaded document"


def plan(llm: LLM, title: str, lead: str, headings: list[str]) -> dict:
    out = llm.json("planner", P.PLANNER_SYS, P.planner_user(title, lead, headings), Plan,
                   ctx={"title": title, "headings": headings, "lead": lead})
    qs = [q.strip() for q in out.questions if q.strip()][:6]
    if not qs:
        qs = [f"What is the main contribution of {title}?", "What are the key results?", "What are the limitations?"]
    return {**out.model_dump(), "questions": qs}


def draft_claims(llm: LLM, title: str, items: list[tuple[str, str, str]], n_min: int, n_max: int) -> list[dict]:
    out = llm.json("writer.claims", P.CLAIMS_SYS, P.claims_user(title, P.evidence_block(items), n_min, n_max),
                   ClaimSet, ctx={"items": items, "n_max": n_max})
    claims = []
    for i, c in enumerate(out.claims[:n_max], 1):
        d = c.model_dump()
        d["id"] = f"C{i}"
        d["evidence"] = [re.sub(r"[^A-Za-z0-9]", "", e).upper() for e in d["evidence"]]
        claims.append(d)
    return claims


def verify(llm: LLM, claim: dict, items: list[tuple[str, str, str]], code_notes: list[str]) -> dict:
    out = llm.json("verifier", P.VERIFY_SYS, P.verify_user(claim["text"], P.evidence_block(items), code_notes),
                   Verdict, ctx={"claim": claim, "items": items}, temperature=0.0)
    return out.model_dump()


def revise(llm: LLM, claim: dict, problem: str, action: str, items: list[tuple[str, str, str]]) -> dict:
    out = llm.json("reviser", P.REVISE_SYS, P.revise_user(claim["text"], problem, action, P.evidence_block(items)),
                   Revision, ctx={"claim": claim, "items": items, "action": action})
    d = out.model_dump()
    d["evidence"] = [re.sub(r"[^A-Za-z0-9]", "", e).upper() for e in d["evidence"]]
    return d


def write_script(llm: LLM, title: str, claims: list[dict], words: tuple[int, int], url: str,
                 skill: str | None = None) -> dict:
    out = llm.json("writer.script", skills.system(P.SCRIPT_SYS, skill, "Script"), P.script_user(title, claims, words, source_name(url)), Script,
                   ctx={"title": title, "claims": claims, "words": words})
    return out.model_dump()


def fix_script(llm: LLM, script: dict, issues: list[str], claims: list[dict], words: tuple[int, int],
               skill: str | None = None) -> dict:
    user = P.script_user("", claims, words, "") + "\n\n" + P.script_fix_user(json.dumps(script, indent=1), issues)
    out = llm.json("writer.fix", skills.system(P.SCRIPT_SYS, skill, "Script"), user, Script,
                   ctx={"script": script, "issues": issues, "claims": claims, "words": words})
    return out.model_dump()


def write_posts(llm: LLM, title: str, claims: list[dict], url: str, skill: str | None = None) -> dict:
    out = llm.json("writer.posts", skills.system(P.POSTS_SYS, skill, "Posts"), P.posts_user(title, claims, source_name(url)), Posts,
                   ctx={"title": title, "claims": claims})
    d = out.model_dump()
    d["hashtags"] = ["#" + h.lstrip("#").replace(" ", "") for h in d["hashtags"] if h.strip("# ")][:5]
    return d
