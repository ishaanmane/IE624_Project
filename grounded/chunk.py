"""Section-aware chunking.

Paragraphs are atomic: a chunk is a run of consecutive paragraphs from ONE section,
up to `chunk_tokens`. A paragraph longer than the limit is split at sentence ends.
Each chunk keeps the list of paragraph ids it covers, so every evidence id (E7)
maps back to exact source paragraphs (P31, P32) and their section/page.
The embedded text gets a short contextual header: "<title> > <section>".
"""
from __future__ import annotations

import re

from .extract import ntokens

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_long(text: str, limit: int) -> list[str]:
    sents = SENT.split(text)
    out, cur = [], ""
    for s in sents:
        if cur and ntokens(cur + " " + s) > limit:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return out


def chunk_document(doc: dict, chunk_tokens: int = 400, min_chunk_tokens: int = 60) -> list[dict]:
    units: list[tuple[str, str, int | None, str]] = []  # (pid, section, page, text)
    for p in doc["paragraphs"]:
        if ntokens(p["text"]) > chunk_tokens:
            for piece in _split_long(p["text"], chunk_tokens):
                units.append((p["pid"], p["section"], p.get("page"), piece))
        else:
            units.append((p["pid"], p["section"], p.get("page"), p["text"]))

    chunks: list[dict] = []
    cur: list[tuple] = []

    def emit():
        if not cur:
            return
        text = "\n".join(u[3] for u in cur)
        pids = list(dict.fromkeys(u[0] for u in cur))
        pages = sorted({u[2] for u in cur if u[2]})
        chunks.append({
            "eid": f"E{len(chunks) + 1}",
            "section": cur[0][1],
            "pages": pages,
            "pids": pids,
            "text": text,
            "embed_text": f"{doc['title']} > {cur[0][1]}\n{text}",
            "n_tokens": ntokens(text),
        })

    for u in units:
        same_section = not cur or cur[-1][1] == u[1]
        size = sum(ntokens(x[3]) for x in cur)
        if cur and (not same_section or size + ntokens(u[3]) > chunk_tokens):
            # tiny trailing section piece: merge forward instead of emitting a stub
            if not same_section and size < min_chunk_tokens and size + ntokens(u[3]) <= chunk_tokens:
                cur.append(u)
                continue
            emit()
            cur = []
        cur.append(u)
    emit()
    return chunks


def location_of_chunk(chunk: dict) -> str:
    bits = [chunk["section"]]
    if chunk.get("pages"):
        pg = chunk["pages"]
        bits.append(f"p.{pg[0]}" if len(pg) == 1 else f"pp.{pg[0]}-{pg[-1]}")
    ps = chunk["pids"]
    bits.append(f"¶{ps[0][1:]}" if len(ps) == 1 else f"¶{ps[0][1:]}-{ps[-1][1:]}")
    return ", ".join(bits)
