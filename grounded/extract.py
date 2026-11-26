"""Source preparation: URL / PDF -> structured document with locations.

Every paragraph keeps a stable id (P1, P2, ...), its section heading and, for PDFs,
its page number. These locations are what evidence links point back to.

HTML: trafilatura XML output (keeps <head> headings, <p>, <list>, <table>).
PDF:  pdfplumber lines with font sizes, two-column detection, header/footer removal,
      de-hyphenation. Text after a References/Bibliography heading is dropped (logged).
"""
from __future__ import annotations

import hashlib
import io
import re
import statistics
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import requests

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
REF_HEAD = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited)\s*$", re.I)
NUM_HEAD = re.compile(r"^\s*((\d+(\.\d+)*\.?)|([A-H](\.\d+)*\.?))\s+[A-Z][^.]{1,80}$")
NAMED_HEAD = re.compile(
    r"^\s*(abstract|introduction|related work|background|method(s|ology)?|approach|experiments?|"
    r"results|evaluation|discussion|analysis|conclusions?|limitations|acknowledg(e)?ments?|appendix)\s*$",
    re.I,
)


def ntokens(text: str) -> int:
    """Cheap token estimate (about 1.33 tokens per English word)."""
    return int(len(text.split()) * 1.33) + 1


def doc_id_for(source: str) -> str:
    m = re.search(r"arxiv\.org/(abs|pdf|html)/(\d{4}\.\d{4,5})", source)
    if m:
        return f"arxiv-{m.group(2)}"
    host = urlparse(source).netloc.replace("www.", "") or "local"
    return f"{host.split('.')[0]}-{hashlib.sha1(source.encode()).hexdigest()[:8]}"


def _arxiv_pdf(url: str) -> str | None:
    m = re.search(r"arxiv\.org/(abs|pdf|html)/(\d{4}\.\d{4,5}(v\d+)?)", url)
    return f"https://arxiv.org/pdf/{m.group(2)}" if m else None


def fetch(source: str, timeout: int = 60) -> tuple[bytes, str]:
    """Return (bytes, kind) where kind is 'pdf' or 'html'."""
    p = Path(source)
    if p.exists():
        data = p.read_bytes()
        return data, "pdf" if data[:4] == b"%PDF" else "html"
    url = _arxiv_pdf(source) or source
    r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    r.raise_for_status()
    kind = "pdf" if (r.content[:4] == b"%PDF" or "pdf" in r.headers.get("content-type", "")) else "html"
    return r.content, kind


BOILER = re.compile(r"(techcrunch event|disrupt 20\d\d|save up to \$|register now|tickets are live|"
                    r"sign up for (our|the) newsletter|subscribe to (our|the)|all rights reserved|cookie)", re.I)


# ----------------------------------------------------------------------------- HTML
def parse_html(html: bytes | str, source: str = "") -> dict:
    import trafilatura
    from lxml import etree

    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="replace")
    xml = trafilatura.extract(
        html, output_format="xml", include_formatting=False, include_tables=True,
        include_comments=False, with_metadata=True, favor_recall=True, url=source or None,
    )
    if not xml:
        raise ValueError("trafilatura found no main text")
    root = etree.fromstring(xml.encode("utf-8"))
    meta = trafilatura.extract_metadata(html)
    title = (root.get("title") or (meta.title if meta else "") or "").strip()
    paras: list[dict] = []
    section = "Introduction"
    main = root.find("main")
    for el in (main if main is not None else root).iter():
        tag = el.tag
        if tag == "head":
            t = " ".join("".join(el.itertext()).split())
            if t:
                if REF_HEAD.match(t):
                    break
                section = t
            continue
        if tag == "p" and el.getparent() is not None and el.getparent().tag in ("item", "cell"):
            continue
        if tag in ("p", "quote"):
            t = " ".join("".join(el.itertext()).split())
        elif tag == "list":
            items = [" ".join("".join(i.itertext()).split()) for i in el.findall("item")]
            t = " • ".join(i for i in items if i)
        elif tag == "table":
            rows = []
            for row in el.findall(".//row"):
                cells = [" ".join("".join(c.itertext()).split()) for c in row.findall("cell")]
                rows.append(" | ".join(cells))
            t = "Table: " + " ; ".join(r for r in rows if r.strip(" |"))
        else:
            continue
        if len(t) >= 25 and not (len(t) < 400 and BOILER.search(t)):
            paras.append({"section": section, "page": None, "text": t})
    return _finish(paras, title, source, "html")


# ----------------------------------------------------------------------------- PDF
def _line_size(line: dict) -> float:
    sizes = [c.get("size", 0) for c in line.get("chars", []) if c.get("text", "").strip()]
    return round(statistics.median(sizes), 1) if sizes else 0.0


def _line_bold(line: dict) -> bool:
    names = [c.get("fontname", "") for c in line.get("chars", []) if c.get("text", "").strip()]
    return bool(names) and sum("Bold" in n or "bold" in n or "Medi" in n for n in names) > 0.6 * len(names)


XTOL = {"x_tolerance_ratio": 0.15}  # LaTeX PDFs have no space chars; default tolerance glues words


def _is_two_column(page) -> bool:
    words = page.extract_words(**XTOL)
    if len(words) < 80:
        return False
    w = float(page.width)
    crossing = sum(1 for x in words if x["x0"] < 0.5 * w < x["x1"])
    left = sum(1 for x in words if x["x1"] <= 0.5 * w)
    right = sum(1 for x in words if x["x0"] >= 0.5 * w)
    return crossing / len(words) < 0.03 and left > 0.25 * len(words) and right > 0.25 * len(words)


def _page_lines(page) -> list[dict]:
    page = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
    regions = []
    if _is_two_column(page):
        w, h = float(page.width), float(page.height)
        # a full-width band on top (title, authors) is read first, then left and right columns
        words = page.extract_words(**XTOL)
        cross = [x["bottom"] for x in words if x["x0"] < 0.5 * w < x["x1"] and x["bottom"] < 0.5 * h]
        band = min(max(cross) + 2, h) if cross else 0
        if band > 0:
            regions.append(page.crop((0, 0, w, band)))
        regions += [page.crop((0, band, w / 2, h)), page.crop((w / 2, band, w, h))]
    else:
        regions = [page]
    lines = []
    for reg in regions:
        raw = [ln for ln in reg.extract_text_lines(layout=False, strip=True, return_chars=True, **XTOL)
               if ln["text"].strip()]
        if raw:
            margin = Counter(round(ln["x0"]) for ln in raw).most_common(1)[0][0]
            right = max(ln["x1"] for ln in raw)
        for ln in raw:
            lines.append({"text": ln["text"].strip(), "top": ln["top"], "bottom": ln["bottom"],
                          "indent": ln["x0"] - margin, "short": right - ln["x1"] > 0.15 * (right - margin),
                          "size": _line_size(ln), "bold": _line_bold(ln)})
        lines.append({"text": "", "break": True})  # column / page boundary
    return lines


def parse_pdf(data: bytes, source: str = "") -> dict:
    import pdfplumber

    pages: list[list[dict]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        meta_title = (pdf.metadata or {}).get("Title", "") or ""
        for page in pdf.pages:
            pages.append(_page_lines(page))

    # repeated header/footer lines and bare page numbers
    counts = Counter(t for pg in pages for t in {l["text"] for l in pg if l.get("text")})
    repeated = {t for t, c in counts.items() if c >= max(3, 0.5 * len(pages)) and len(t) < 120}
    all_sizes = [l["size"] for pg in pages for l in pg if l.get("text") and len(l["text"]) > 40]
    body = statistics.mode(all_sizes) if all_sizes else 10.0

    first = [l for l in pages[0] if l.get("text")][:15] if pages else []
    top = max((l["size"] for l in first), default=0)
    title_lines = []
    for l in first:  # consecutive largest-font lines at the top of page 1
        if l["size"] >= top - 0.5:
            title_lines.append(l["text"])
        elif title_lines:
            break
    title = meta_title.strip()
    if not title or len(title) < 8 or title.lower().startswith(("microsoft", "untitled")):
        title = " ".join(title_lines) or Path(source).stem
    title_set = set(title_lines)

    paras: list[dict] = []
    section, buf, buf_page = "Front matter", [], 1
    prev = None
    stopped = False

    def flush():
        nonlocal buf
        if buf:
            text = ""
            for piece in buf:
                if text.endswith("-") and piece[:1].islower():
                    text = text[:-1] + piece
                else:
                    text = (text + " " + piece).strip()
            text = " ".join(text.split())
            if len(text) >= 25:
                paras.append({"section": section, "page": buf_page, "text": text})
        buf = []

    for pno, lines in enumerate(pages, start=1):
        if stopped:
            break
        for l in lines:
            if l.get("break"):
                prev = None
                continue
            t = l["text"]
            if t in repeated or re.fullmatch(r"\d{1,3}", t):
                continue
            if t.lower().startswith("arxiv:"):
                continue
            short = len(t) < 90 and len(t.split()) <= 12 and not t.endswith((".", ","))
            is_head = short and (
                REF_HEAD.match(t)
                or NAMED_HEAD.match(t)
                or (NUM_HEAD.match(t) and (l["size"] >= body + 0.5 or l["bold"]))
                or (l["size"] >= body + 1.5 and len(t) > 3)
            )
            if pno == 1 and (t == title or t in title_set):
                continue
            if is_head:
                flush()
                if REF_HEAD.match(t):
                    stopped = True
                    break
                section = re.sub(r"^\s*[\dA-H]+(\.\d+)*\.?\s+", "", t).strip() or t
                prev = None
                continue
            new_para = False
            if prev is not None:
                gap = l["top"] - prev["bottom"]
                lh = max(prev["bottom"] - prev["top"], 6)
                ends = prev["text"].rstrip().endswith((".", ":", "?", "!"))
                if gap > 0.75 * lh:  # vertical space between paragraphs
                    new_para = True
                elif l["indent"] > 6 and ends:  # LaTeX-style first-line indent
                    new_para = True
                elif prev["short"] and ends:  # previous line ended a paragraph early
                    new_para = True
            if new_para:
                flush()
            if not buf:
                buf_page = pno
            buf.append(t)
            prev = l
    flush()
    paras = [p for p in paras if not _junk(p["text"])]
    abs_i = next((i for i, p in enumerate(paras) if p["section"].lower() == "abstract"), None)
    if abs_i is not None and abs_i <= 12:
        paras = paras[abs_i:]  # author names, affiliations, emails
    doc = _finish(paras, title, source, "pdf")
    doc["references_stripped"] = stopped
    return doc


def _junk(text: str) -> bool:
    """Figure labels and axis ticks extracted as text: mostly 1-character tokens."""
    toks = text.split()
    if len(toks) < 6:
        return False
    single = sum(1 for t in toks if len(t) == 1 and t.isalpha())
    return single / len(toks) > 0.3 or ("@" in text and len(toks) < 25)


def _finish(paras: list[dict], title: str, source: str, kind: str) -> dict:
    out = []
    for i, p in enumerate(paras, start=1):
        out.append({"pid": f"P{i}", **p})
    return {
        "doc_id": doc_id_for(source) if source else "local",
        "source": source,
        "title": title or "Untitled",
        "kind": kind,
        "paragraphs": out,
        "n_tokens": sum(ntokens(p["text"]) for p in out),
    }


def load_document(source: str) -> dict:
    data, kind = fetch(source)
    doc = parse_pdf(data, source) if kind == "pdf" else parse_html(data, source)
    if len(doc["paragraphs"]) < 3:
        raise ValueError(f"extraction produced only {len(doc['paragraphs'])} paragraphs for {source}")
    return doc


def location(doc: dict, pid: str) -> str:
    """Human-readable location, e.g. 'Results, p.6, ¶41'."""
    for p in doc["paragraphs"]:
        if p["pid"] == pid:
            bits = [p["section"]]
            if p.get("page"):
                bits.append(f"p.{p['page']}")
            bits.append(f"¶{pid[1:]}")
            return ", ".join(bits)
    return pid
