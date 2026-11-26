"""Code-level checks (deterministic, no LLM).

1. Claim checks (before the LLM verifier): evidence ids exist, the quote is an exact span
   of the cited evidence, and every number in the claim is in the cited evidence, is a valid
   derivation of cited numbers, or else is flagged (wrong citation / not in source /
   percentage-point confusion). Each failure suggests a repair action for the controller.
2. Surface checks (after writing): every number in narration, on-screen text, titles and
   posts must come from an accepted claim; scene claim ids must exist; stat scenes must show
   a claim number; narration length must fit the video length.
"""
from __future__ import annotations

import difflib
import re

from .numbers import Num, derive, find_numbers, in_numbers, same_number


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    s = re.sub(r"-\s+", "", s)  # pdf hyphenation leftovers
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%.,'\- ]+", " ", s)).strip()


def find_span(quote: str, text: str, min_ratio: float = 0.85) -> tuple[int, int] | None:
    """Locate quote in text. Exact (normalised) match, else best fuzzy window. Returns offsets
    into the normalised text, or None."""
    q, t = _norm(quote), _norm(text)
    if len(q) < 12:
        return None
    i = t.find(q)
    if i >= 0:
        return i, i + len(q)
    sm = difflib.SequenceMatcher(None, t, q, autojunk=False)
    blocks = sm.get_matching_blocks()
    matched = sum(b.size for b in blocks if b.size >= 4)
    if matched / len(q) >= min_ratio:
        good = [b for b in blocks if b.size >= 4]
        return good[0].a, good[-1].a + good[-1].size
    return None


def check_claim(claim: dict, evidence: dict[str, str], doc_numbers: list[Num]) -> dict:
    issues, notes, action = [], [], None
    cited = [e for e in claim.get("evidence", []) if e in evidence]
    unknown = [e for e in claim.get("evidence", []) if e not in evidence]
    if unknown:
        issues.append(f"unknown evidence id(s) {unknown}")
        action = "retrieve"
    if not cited:
        issues.append("no valid evidence cited")
        action = "retrieve"
    cited_text = "\n".join(evidence[e] for e in cited)
    span = find_span(claim.get("quote", ""), cited_text) if cited else None
    if cited and span is None:
        issues.append("quote is not an exact span of the cited evidence")
        action = action or "recite"
    pool = find_numbers(cited_text)
    derived = []
    for n in find_numbers(claim.get("text", "")):
        if in_numbers(n, pool):
            continue
        how = derive(n, pool, claim.get("text", ""))
        if how == "difference_pp_confusion":
            issues.append(f"'{n.raw}' looks like a percentage-point difference written as a percent")
            action = "narrow"
        elif how:
            derived.append(f"{n.raw} = {how}")
        elif in_numbers(n, doc_numbers):
            issues.append(f"number '{n.raw}' is in the article but not in the cited evidence")
            action = action or "recite"
        else:
            issues.append(f"number '{n.raw}' does not appear in the article")
            action = "narrow"
    if derived:
        notes.append("derived numbers: " + ", ".join(derived))
    return {"ok": not issues, "issues": issues, "notes": notes, "action": action, "span_found": span is not None}


# --------------------------------------------------------------------------- surface
def surface_texts(script: dict | None, posts: dict | None) -> list[tuple[str, str]]:
    out = []
    if script:
        out.append(("title", script.get("title", "")))
        for i, s in enumerate(script.get("scenes", []), 1):
            out.append((f"scene{i}.narration", s.get("narration", "")))
            out.append((f"scene{i}.headline", s.get("headline", "")))
            for b in s.get("bullets", []) or []:
                out.append((f"scene{i}.bullet", b))
            if s.get("stat_value"):
                out.append((f"scene{i}.stat", f"{s.get('stat_value')} {s.get('stat_label', '')}"))
    if posts:
        for k in ("youtube_title", "youtube_description", "instagram_caption", "linkedin_post"):
            out.append((k, posts.get(k, "")))
    return out


def all_surface_text(script: dict | None, posts: dict | None) -> str:
    return "\n".join(t for _, t in surface_texts(script, posts) if t)


def narration_words(script: dict) -> int:
    return sum(len(s.get("narration", "").split()) for s in script.get("scenes", []))


def check_surface(script: dict, posts: dict | None, claims: list[dict], words: tuple[int, int]) -> dict:
    issues: list[str] = []
    style: list[str] = []
    claim_ids = {c["id"] for c in claims}
    pool = [n for c in claims for n in find_numbers(c["text"])]
    untraced = []
    for where, text in surface_texts(script, posts):
        for n in find_numbers(text):
            if in_numbers(n, pool) or derive(n, pool, text) not in (None, "difference_pp_confusion"):
                continue
            if n.kind == "plain" and n.value < 10 and n.decimals == 0 and where.endswith(("bullet", "headline")):
                continue  # small list counts on screen
            untraced.append(f"{where}: '{n.raw}'")
    if untraced:
        issues.append("numbers not in any accepted claim -> " + "; ".join(untraced[:8]))
    for i, s in enumerate(script.get("scenes", []), 1):
        bad = [c for c in s.get("claim_ids", []) if c not in claim_ids]
        if bad:
            issues.append(f"scene {i} cites unknown claim ids {bad}")
        if s.get("kind") == "stat":
            sv = find_numbers(s.get("stat_value", ""))
            if not sv or not any(same_number(p, sv[0]) for p in pool):
                issues.append(f"scene {i} is a stat scene but stat_value '{s.get('stat_value')}' is not a claim number")
    n = narration_words(script)
    if n < words[0] * 0.85 or n > words[1] * 1.1:
        style.append(f"narration has {n} words, target {words[0]}-{words[1]}")
    text = all_surface_text(script, posts)
    if ";" in text:
        style.append("contains semicolons, rewrite as separate sentences")
    scenes = script.get("scenes", [])
    if not scenes or scenes[0].get("kind") != "hook":
        style.append("first scene must be kind 'hook'")
    if not scenes or scenes[-1].get("kind") != "outro":
        style.append("last scene must be kind 'outro'")
    return {"ok": not issues, "clean": not issues and not style, "hard_issues": issues, "style_issues": style,
            "issues": issues + style, "untraced_numbers": len(untraced), "narration_words": n,
            "claims_used": sorted({c for s in scenes for c in s.get("claim_ids", []) if c in claim_ids})}
