"""Structured outputs for each LLM role. The JSON schema of these models is sent to the LLM."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


def S(n: int) -> dict:
    """maxLength hint for the model's JSON grammar (not enforced by pydantic)."""
    return {"maxLength": n}


def N(n: int) -> dict:
    """maxItems hint for the model's JSON grammar (not enforced by pydantic)."""
    return {"maxItems": n}

ClaimKind = Literal["contribution", "method", "result", "comparison", "limitation", "context"]


# --------------------------------------------------------------------------- planner
class Plan(BaseModel):
    topic: str = Field(description="One sentence: what the article is about", json_schema_extra=S(200))
    angle: str = Field(description="Why a general tech audience should care, one sentence", json_schema_extra=S(200))
    questions: list[str] = Field(description="4-6 retrieval questions: main contribution, how it works, "
                                             "key quantitative results, comparison to prior work, limitations",
                                 json_schema_extra=N(6))


# --------------------------------------------------------------------------- writer: factual plan
class Claim(BaseModel):
    id: str = Field(description="C1, C2, ...", json_schema_extra=S(4))
    kind: ClaimKind
    text: str = Field(description="One atomic factual statement in plain English", json_schema_extra=S(300))
    evidence: list[str] = Field(description="Evidence ids that support it, e.g. ['E3']", json_schema_extra=N(3))
    quote: str = Field(description="Exact supporting span copied word for word from the cited evidence (one or two sentences)",
                       json_schema_extra=S(400))


class ClaimSet(BaseModel):
    claims: list[Claim] = Field(json_schema_extra=N(7))


# --------------------------------------------------------------------------- verifier
class Verdict(BaseModel):
    label: Literal["supported", "contradicted", "insufficient"]
    entity_ok: bool = Field(description="Claim talks about the same system/method/dataset as the evidence")
    numbers_ok: bool = Field(description="Every number, unit and comparison matches the evidence")
    qualifiers_ok: bool = Field(description="Hedges/conditions in the evidence are kept (e.g. 'on benchmark X')")
    problem: str = Field(description="Empty if supported, else one short sentence on what is wrong",
                         json_schema_extra=S(200))


class Revision(BaseModel):
    drop: bool = Field(description="true if no version of the claim is supported by the evidence")
    text: str = Field(description="Rewritten claim (empty if drop)", json_schema_extra=S(300))
    evidence: list[str] = Field(json_schema_extra=N(3))
    quote: str = Field(json_schema_extra=S(400))


# --------------------------------------------------------------------------- writer: script and posts
SceneKind = Literal["hook", "stat", "points", "quote", "outro"]


class Scene(BaseModel):
    kind: SceneKind
    narration: str = Field(description="What the narrator says in this scene (1-3 short sentences)",
                           json_schema_extra=S(350))
    headline: str = Field(description="On-screen headline, max 8 words", json_schema_extra=S(70))
    bullets: list[str] = Field(default_factory=list, description="Only for 'points': 2-3 items, max 6 words each",
                               json_schema_extra=N(4))
    stat_value: str = Field(default="", description="Only for 'stat': the number exactly as in a claim, e.g. '49%'",
                            json_schema_extra=S(20))
    stat_label: str = Field(default="", description="Only for 'stat': what the number measures, max 6 words",
                            json_schema_extra=S(60))
    claim_ids: list[str] = Field(default_factory=list, description="Claims this scene states", json_schema_extra=N(4))


class Script(BaseModel):
    title: str = Field(description="Video title, max 70 characters", json_schema_extra=S(90))
    scenes: list[Scene] = Field(json_schema_extra=N(8))


class Posts(BaseModel):
    youtube_title: str = Field(description="Max 90 characters, ends with #Shorts", json_schema_extra=S(100))
    youtube_description: str = Field(description="2-3 sentences", json_schema_extra=S(500))
    instagram_caption: str = Field(description="Hook line first, 2-4 short lines", json_schema_extra=S(600))
    hashtags: list[str] = Field(description="3-5 hashtags without spaces", json_schema_extra=N(6))
    linkedin_post: str = Field(description="120-220 words, professional, short paragraphs, no hashtags inside",
                               json_schema_extra=S(2000))


class SceneCheck(BaseModel):
    supported: bool = Field(description="true if every fact in the text is stated by the claims")
    unsupported_parts: list[str] = Field(description="Exact phrases that add facts, numbers, comparisons or "
                                                     "qualifiers not in the claims (empty if supported)",
                                         json_schema_extra=N(3))


# --------------------------------------------------------------------------- judge (evaluation)
class AtomicClaims(BaseModel):
    claims: list[str] = Field(description="Every atomic factual claim made in the content, one per item",
                              json_schema_extra=N(40))


class ClaimJudgement(BaseModel):
    index: int
    label: Literal["supported", "contradicted", "not_found"]
    paragraphs: list[str] = Field(description="Paragraph ids (P..) that support or contradict it",
                                  json_schema_extra=N(5))
    reason: str = Field(description="One short sentence", json_schema_extra=S(200))


class ClaimJudgements(BaseModel):
    judgements: list[ClaimJudgement]


class CoverageItem(BaseModel):
    index: int
    covered: Literal["yes", "partial", "no"]


class Coverage(BaseModel):
    items: list[CoverageItem]


class KeyPoint(BaseModel):
    text: str
    paragraphs: list[str] = Field(description="Paragraph ids (P..) that state this point")


class KeyPoints(BaseModel):
    key_points: list[KeyPoint] = Field(json_schema_extra=N(6))
