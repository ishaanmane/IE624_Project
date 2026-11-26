"""Prompts for every LLM role. Kept in one file so they can be frozen before the held-out run.

PROMPT_VERSION is written into every run so results can be tied to exact prompts.
"""
from __future__ import annotations

PROMPT_VERSION = "v1.2-2026-11-26"


def evidence_block(items: list[tuple[str, str, str]]) -> str:
    """items: (id, location, text)"""
    return "\n\n".join(f"[{i}] ({loc})\n{txt}" for i, loc, txt in items)


# ----------------------------------------------------------------------------- planner
PLANNER_SYS = """You plan short educational social media content about technical articles.
You see only the article title, its opening passage and its section headings.
Write retrieval questions that will find the passages needed to explain the article accurately.
Return JSON only."""


def planner_user(title: str, lead: str, headings: list[str], n_questions: int = 5) -> str:
    hs = "\n".join(f"- {h}" for h in headings[:40])
    return f"""TITLE: {title}

OPENING PASSAGE:
{lead}

SECTION HEADINGS:
{hs}

Write {n_questions} specific retrieval questions. Cover, in this order:
1. the main contribution or news,
2. how it works (method or mechanism),
3. the key quantitative results (ask for exact numbers, benchmarks, datasets),
4. how it compares with previous approaches or competitors,
5. limitations, caveats or open questions.
Use the article's own terms (system names, datasets) in the questions."""


# ----------------------------------------------------------------------------- claim drafting (shared factual plan)
CLAIMS_SYS = """You extract a factual plan for a 50-second explainer video from source evidence.
Rules:
- Use ONLY the evidence given. Never add outside knowledge.
- Each claim is ONE atomic statement a general tech audience can understand.
- Keep the exact numbers, units, benchmark/dataset names and conditions from the evidence.
- If the evidence says "on X" or "up to" or "in our experiments", keep that qualifier.
- Do not compute new numbers unless it is a simple difference; a change from 80% to 84% is
  "4 percentage points", never "4%".
- Cite the evidence id(s) and copy a supporting quote word for word from that evidence.
Return JSON only."""


def claims_user(title: str, evidence: str, n_min: int, n_max: int) -> str:
    return f"""ARTICLE: {title}

EVIDENCE:
{evidence}

Write {n_min}-{n_max} claims for the video, in a logical story order:
first the main contribution ("contribution"), then how it works ("method"),
then 2-3 concrete results with numbers if the evidence has them ("result"/"comparison"),
and one limitation or caveat if the evidence states one ("limitation").
Give ids C1, C2, ... Each claim's "quote" must be copied exactly from the cited evidence."""


# ----------------------------------------------------------------------------- verifier
VERIFY_SYS = """You are a strict fact checker. Decide whether a claim is fully supported by the evidence.
Check: the entity (same system/model/dataset), every number and unit, comparisons
(more/less, better/worse, X times), and qualifiers (conditions, "up to", benchmark names).
- supported: everything in the claim is stated or directly implied by the evidence.
- contradicted: the evidence says something different (wrong number, wrong direction, wrong entity).
- insufficient: the evidence does not say enough to confirm the claim.
Finding the same numbers in the evidence is not enough: the claim must use them the same way.
Return JSON only."""


def verify_user(claim: str, evidence: str, code_notes: list[str]) -> str:
    notes = ("\nAutomatic number checks noted: " + "; ".join(code_notes)) if code_notes else ""
    return f"""EVIDENCE:
{evidence}

CLAIM: {claim}{notes}

Judge the claim."""


# ----------------------------------------------------------------------------- reviser
REVISE_SYS = """You repair a factual claim so that it is fully supported by the evidence.
Make the claim narrower or more precise instead of guessing. Keep its role in the story.
If the evidence does not support any version of it, set drop=true.
Use only evidence ids shown below and copy the quote word for word. Return JSON only."""

ACTION_HINT = {
    "recite": "The number appears elsewhere in the article. Re-cite the passage that states it.",
    "retrieve": "The cited passage did not support the claim. New passages were retrieved; use them.",
    "narrow": "The claim conflicts with the evidence. Rewrite it to say exactly what the evidence says.",
}


def revise_user(claim: str, problem: str, action: str, evidence: str) -> str:
    return f"""CLAIM: {claim}
PROBLEM FOUND: {problem}
ACTION: {ACTION_HINT.get(action, action)}

EVIDENCE:
{evidence}

Return the repaired claim (or drop=true)."""


# ----------------------------------------------------------------------------- script writer
SCRIPT_SYS = """You write narration and on-screen text for a vertical explainer video (YouTube Shorts / Reels).
Rules:
- State ONLY the facts in the numbered claims. No other facts, no other numbers.
- Do not use digits except figures that appear in the claims. Write small counts as words.
- Plain, friendly English for a curious tech audience. Short sentences. No hype words like
  "revolutionary" or "game-changer". No semicolons.
- Every scene that states a fact lists its claim ids in claim_ids. Never write claim ids (C1, C2)
  inside narration, headlines or bullets: they are read aloud.
- Do not add details from general knowledge, even if true (no extra numbers, benefits or comparisons).
Return JSON only."""


def script_user(title: str, claims: list[dict], words: tuple[int, int], source_name: str) -> str:
    cl = "\n".join(f"{c['id']}: {c['text']}" for c in claims)
    return f"""SOURCE: "{title}" ({source_name})

CLAIMS:
{cl}

Write 6-7 scenes. The narration is read aloud for 45-58 seconds, so the TOTAL narration must be
{words[0]}-{words[1]} words. Short scripts are a failure. Budget: hook 15-20 words, each fact scene
2-3 sentences and 25-35 words, outro 10-15 words.
Scene plan:
1. kind "hook": a curiosity question or surprising fact that names the subject.
2-6. one scene per claim, in the claims' order. Choose the kind:
   - "stat" ONLY if that claim contains a number. stat_value = that number copied exactly from the
     claim (e.g. "61%", "4x", "1 million"). Never a claim id, never empty.
   - "points" when the claim lists 2-3 things. Put them in bullets (max 6 words each), not in narration.
   - "quote" otherwise (contribution, method, limitation).
Last. kind "outro": one-line takeaway plus "Source in the description."
Headlines max 8 words."""


def script_fix_user(previous: str, issues: list[str]) -> str:
    iss = "\n".join(f"- {i}" for i in issues)
    return f"""Your script has problems:
{iss}

Previous script JSON:
{previous}

Fix ONLY these problems. Where a part says something the claims do not, delete it or rewrite it
to say only what a claim says. Keep every scene's claim_ids filled. Return the full corrected script JSON."""


# ----------------------------------------------------------------------------- scene check (variant C)
SCENE_CHECK_SYS = """You check short video text against a list of verified claims.
The text may only state what the claims state. Rewording is fine. Flag any part that adds a fact, number,
comparison, benefit, cause or qualifier that no claim states, even if it is true in general.
Questions, calls to action and "source in the description" are fine. Return JSON only."""


def scene_check_user(text: str, claims: list[dict]) -> str:
    cl = "\n".join(f"{c['id']}: {c['text']}" for c in claims)
    return f"""CLAIMS:
{cl}

TEXT:
{text}

Is every fact in the text stated by the claims? Quote any unsupported parts exactly."""


# ----------------------------------------------------------------------------- posts writer
POSTS_SYS = """You write platform posts that accompany a short explainer video.
Use ONLY the facts in the numbered claims. No other numbers. No semicolons. Return JSON only."""


def posts_user(title: str, claims: list[dict], source_name: str) -> str:
    cl = "\n".join(f"{c['id']}: {c['text']}" for c in claims)
    return f"""SOURCE: "{title}" ({source_name})

CLAIMS:
{cl}

Write:
- youtube_title (max 90 chars, ends with #Shorts),
- youtube_description (2-3 sentences),
- instagram_caption (first line is a hook, then 2-4 short lines),
- hashtags (3-5, no spaces),
- linkedin_post (120-220 words, short paragraphs, a clear takeaway, ends with a question to readers).
Do not include links. The source link is added automatically."""


# ----------------------------------------------------------------------------- judge (evaluation only)
JUDGE_EXTRACT_SYS = """You split generated social media content into atomic factual claims.
An atomic claim states one checkable fact (about a system, a result, a number, a comparison,
a method, a limitation). Ignore opinions, calls to action, questions and generic filler.
Keep numbers and qualifiers inside the claim. Return JSON only."""


def judge_extract_user(content: str) -> str:
    return f"""CONTENT:
{content}

List every atomic factual claim."""


JUDGE_LABEL_SYS = """You check claims against a source article, as a careful human annotator would.
For each claim:
- supported: the article states it or directly implies it (same entity, numbers, direction, conditions).
- contradicted: the article states something incompatible (wrong number, entity, direction, missing
  important qualifier that changes the meaning).
- not_found: the article does not contain the information.
Cite the paragraph ids used. Judge faithfulness to the ARTICLE, not to the real world. Return JSON only."""


def judge_label_user(article: str, claims: list[str]) -> str:
    cl = "\n".join(f"{i}. {c}" for i, c in enumerate(claims))
    return f"""ARTICLE (paragraph ids in brackets):
{article}

CLAIMS:
{cl}

Return one judgement per claim, using the claim index."""


JUDGE_CITE_SYS = """You check whether a cited passage supports a claim. Use only the passage.
supported / contradicted / not_found as defined: not_found means the passage does not say it.
Return JSON only."""


def judge_cite_user(pairs: list[tuple[str, str]]) -> str:
    blocks = "\n\n".join(f"{i}. CLAIM: {c}\n   CITED PASSAGE: {e}" for i, (c, e) in enumerate(pairs))
    return f"""{blocks}

Return one judgement per item, using the item index. paragraphs may be empty."""


COVER_SYS = """You check whether generated content conveys each key point of a source article.
yes = the point is clearly conveyed, partial = mentioned but missing an essential part, no = absent.
Return JSON only."""


def cover_user(content: str, key_points: list[str]) -> str:
    kp = "\n".join(f"{i}. {k}" for i, k in enumerate(key_points))
    return f"""CONTENT:
{content}

KEY POINTS:
{kp}

Return one item per key point, using its index."""


ANNOTATE_SYS = """You help annotate a technical article for an evaluation dataset.
Pick the most important points a 50-second explainer should convey, and the paragraphs that state them.
Return JSON only."""


def annotate_user(article: str) -> str:
    return f"""ARTICLE (paragraph ids in brackets):
{article}

List exactly 5 key points: the main contribution/news, how it works, the 1-2 most important
quantitative results (with exact numbers), and the main limitation or caveat if stated.
Each key point: one sentence. List ALL paragraph ids that state it (usually 1-3)."""
