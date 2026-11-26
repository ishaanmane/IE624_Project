"""Surface grounding for variant C: what the viewer sees must stay inside the accepted claims.

1. link_claims: scenes without claim ids get the best-matching claim (word overlap), so every
   fact scene has a citation chip and can be checked.
2. llm_check: an LLM checks each scene (and the posts) against the accepted claims and lists any
   part that adds a fact, number, comparison or qualifier the claims do not state.
3. sanitize: after the fix round, remaining problems are removed deterministically:
   flagged sentences/bullets and sentences with untraced numbers are dropped, a stat scene whose
   value is not a claim number becomes a quote scene, and a stat value is normalised to the
   claim's own spelling ("4" -> "4x").
"""
from __future__ import annotations

import re

from . import prompts as P
from .llm import LLM, LLMError
from .numbers import derive, find_numbers, in_numbers, same_number
from .schemas import SceneCheck

W = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to in and or is are was were be by for with on at as that this it its from than more".split())
SENT = re.compile(r"(?<=[.!?])\s+")


def _words(t: str) -> set[str]:
    return {w for w in W.findall(t.lower()) if w not in STOP and len(w) > 2}


LEAD_ID = re.compile(r"^\s*[\[(]?C\d{1,2}[\])]?\s*[:\-\u2013.]\s*|^\s*[\[(]C\d{1,2}[\])]\s*")
BRACKET_IDS = re.compile(r"\s*[\[(]\s*C\d{1,2}(?:\s*[,;&]\s*C\d{1,2})*\s*[\])]")


def _strip_ids(t: str) -> str:
    t = BRACKET_IDS.sub("", LEAD_ID.sub("", t or ""))
    return re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\s{2,}", " ", t)).strip()


def normalize(script: dict) -> list[str]:
    """Formatting clean-up applied to EVERY variant (presentation, not verification):
    claim-id prefixes removed from spoken/on-screen text, bullet lists the writer put inside the
    narration become bullets + spoken sentences, and a stat scene without a number becomes a quote
    scene. Returns a log of edits."""
    log = []
    for i, s in enumerate(script.get("scenes", []), 1):
        for f in ("narration", "headline", "stat_label"):
            if s.get(f) and _strip_ids(s[f]) != s[f]:
                s[f] = _strip_ids(s[f])
                log.append(f"scene {i}: removed claim ids from {f}")
        if s.get("bullets"):
            s["bullets"] = [_strip_ids(b) for b in s["bullets"] if _strip_ids(b)]
        if s.get("kind") == "stat" and not find_numbers(s.get("stat_value", "")):
            s["kind"], s["stat_value"], s["stat_label"] = "quote", "", ""
            log.append(f"scene {i}: stat scene without a number -> quote")
        if s.get("kind") == "points" and len(s.get("bullets") or []) < 2 and "\n" not in s.get("narration", ""):
            s["kind"] = "quote"
            log.append(f"scene {i}: points scene without bullets -> quote")
    for s in script.get("scenes", []):
        lines = [l.strip() for l in s.get("narration", "").splitlines() if l.strip()]
        items = [re.sub(r"^[-•*]\s*", "", l) for l in lines if re.match(r"^[-•*]\s", l)]
        if items:
            rest = [l for l in lines if not re.match(r"^[-•*]\s", l)]
            if not s.get("bullets"):
                s["bullets"] = items[:4]
            spoken = [i.rstrip(".") + "." for i in items]
            s["narration"] = " ".join(rest + spoken)
        elif len(lines) > 1:
            s["narration"] = " ".join(l if l.endswith((".", "!", "?")) else l + "." for l in lines)
    return log


def link_claims(script: dict, claims: list[dict]) -> int:
    normalize(script)
    linked = 0
    for s in script.get("scenes", []):
        if s.get("claim_ids") or s.get("kind") in ("outro",):
            continue
        text = " ".join([s.get("narration", ""), s.get("headline", ""), " ".join(s.get("bullets") or []),
                         s.get("stat_value", ""), s.get("stat_label", "")])
        tw = _words(text)
        best, score = None, 0.0
        for c in claims:
            cw = _words(c["text"])
            sc = len(tw & cw) / max(min(len(tw), len(cw)), 1)
            if sc > score:
                best, score = c, sc
        if best and score >= 0.3:
            s["claim_ids"] = [best["id"]]
            linked += 1
    return linked


def scene_text(s: dict) -> str:
    parts = [f"Narration: {s.get('narration', '')}", f"Headline: {s.get('headline', '')}"]
    if s.get("bullets"):
        parts.append("Bullets: " + " | ".join(s["bullets"]))
    if s.get("stat_value"):
        parts.append(f"Big number: {s['stat_value']} ({s.get('stat_label', '')})")
    return "\n".join(parts)


def llm_check(llm: LLM, script: dict, posts: dict | None, claims: list[dict]) -> list[dict]:
    """Returns [{"where": "scene 2" | "posts", "parts": [...]}] for content not stated by the claims."""
    out = []
    targets = [(f"scene {i}", scene_text(s)) for i, s in enumerate(script.get("scenes", []), 1)
               if s.get("kind") != "outro"]
    if posts:
        targets.append(("posts", "\n".join(posts.get(k, "") for k in
                                           ("youtube_description", "instagram_caption", "linkedin_post"))))
    for where, text in targets:
        try:
            r = llm.json("surface.check", P.SCENE_CHECK_SYS, P.scene_check_user(text, claims), SceneCheck,
                         ctx={"text": text, "claims": claims}, temperature=0.0)
        except LLMError:
            continue
        parts = [p.strip() for p in r.unsupported_parts if p.strip()]
        if not r.supported and parts:
            out.append({"where": where, "parts": parts[:3]})
    return out


def _bad_sentence(sent: str, pool, flagged: list[str]) -> bool:
    for n in find_numbers(sent):
        if not in_numbers(n, pool) and derive(n, pool, sent) in (None, "difference_pp_confusion"):
            return True
    sw = _words(sent)
    for f in flagged:
        fw = _words(f)
        if fw and len(sw & fw) / len(fw) >= 0.6:
            return True
    return False


def sanitize(script: dict, posts: dict | None, claims: list[dict], llm_issues: list[dict]) -> list[str]:
    """Remove what is still unsupported after the fix round. Returns a log of edits."""
    log = []
    pool = [n for c in claims for n in find_numbers(c["text"])]
    by_scene = {x["where"]: x["parts"] for x in llm_issues}
    claim_by_id = {c["id"]: c for c in claims}
    for i, s in enumerate(script.get("scenes", []), 1):
        flagged = by_scene.get(f"scene {i}", [])
        sents = SENT.split(s.get("narration", "").strip())
        keep = [x for x in sents if not _bad_sentence(x, pool, flagged)]
        if len(keep) < len(sents) and keep:
            log.append(f"scene {i}: removed {len(sents) - len(keep)} narration sentence(s)")
            s["narration"] = " ".join(keep)
        bl = s.get("bullets") or []
        kb = [b for b in bl if not _bad_sentence(b, pool, flagged)]
        if len(kb) < len(bl):
            log.append(f"scene {i}: removed {len(bl) - len(kb)} bullet(s)")
            s["bullets"] = kb
        if s.get("kind") == "points" and len(s.get("bullets") or []) < 2:
            s["kind"] = "quote"
            log.append(f"scene {i}: points -> quote (too few supported bullets)")
        if s.get("kind") == "stat":
            sv = find_numbers(s.get("stat_value", ""))
            cands = [n for cid in s.get("claim_ids", []) if cid in claim_by_id
                     for n in find_numbers(claim_by_id[cid]["text"])]
            match = next((n for n in cands if sv and same_number(n, sv[0])), None)
            if match is None and sv:
                match = next((n for n in cands if n.value == sv[0].value), None)
            if match is None:
                s["kind"], s["stat_value"], s["stat_label"] = "quote", "", ""
                log.append(f"scene {i}: stat value not in claims -> quote scene")
            elif match.raw != s["stat_value"]:
                log.append(f"scene {i}: stat value '{s['stat_value']}' -> '{match.raw}'")
                s["stat_value"] = match.raw
        for field in ("headline", "stat_label"):
            if s.get(field) and _bad_sentence(s[field], pool, []):
                s[field] = re.sub(r"\s*\d[\d.,]*\s*[%x×]?", " ", s[field]).strip()
                log.append(f"scene {i}: removed untraced number from {field}")
    if posts:
        flagged = by_scene.get("posts", [])
        for k in ("youtube_description", "instagram_caption", "linkedin_post"):
            paras = posts.get(k, "").split("\n")
            new = []
            for para in paras:
                sents = SENT.split(para)
                kept = [x for x in sents if not _bad_sentence(x, pool, flagged)]
                if len(kept) < len(sents):
                    log.append(f"{k}: removed {len(sents) - len(kept)} sentence(s)")
                new.append(" ".join(kept))
            posts[k] = "\n".join(new)
    return log
