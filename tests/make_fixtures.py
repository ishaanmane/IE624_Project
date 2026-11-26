"""Create small synthetic test documents (HTML article + two-column PDF paper) in tests/fixtures/."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parent / "fixtures"

SECTIONS = [
    ("Introduction", [
        "We introduce FlashRetriever, a retrieval method that adds a short contextual header to every chunk "
        "before it is embedded. The header names the document and the section so that isolated passages keep "
        "their meaning when they are retrieved on their own.",
        "Large language models answer questions about long documents poorly when the relevant passage is missing "
        "from the prompt. Retrieval-augmented generation helps, but chunks often lose the context they need.",
    ]),
    ("Method", [
        "FlashRetriever prepends the title and the section heading to each chunk and combines BM25 with dense "
        "embeddings using reciprocal rank fusion. A small reranker is optional and was not used in the main results.",
        "Chunks contain between 300 and 500 tokens and never cross a section boundary. The index is built once per "
        "document and takes 2.4 seconds for a 30-page paper on a single GPU.",
    ]),
    ("Results", [
        "On the TechQA benchmark, answer accuracy rose from 80% to 84% when FlashRetriever replaced plain chunking. "
        "The retrieval failure rate fell from 5.7% to 2.9%, a reduction of 49%.",
        "Compared with a reranking baseline, FlashRetriever was 3x faster at query time while matching its recall "
        "at 5 retrieved passages. The full system used 6.1 GB of GPU memory.",
        "Table: Method | Accuracy | Failure rate ; Plain chunks | 80% | 5.7% ; FlashRetriever | 84% | 2.9%",
    ]),
    ("Limitations", [
        "The gains were measured only on English technical documents. Scanned PDFs and documents with complex "
        "tables were not evaluated, and headers do not help when the section title itself is uninformative.",
    ]),
    ("References", [
        "[1] P. Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. 2020.",
    ]),
]
TITLE = "FlashRetriever: Contextual Chunk Headers for Faster, More Accurate Retrieval"


def make_html() -> Path:
    body = [f"<h1>{TITLE}</h1>"]
    for h, paras in SECTIONS:
        body.append(f"<h2>{h}</h2>")
        body += [f"<p>{p}</p>" for p in paras]
    html = f"<html><head><title>{TITLE}</title></head><body><article>{''.join(body)}</article></body></html>"
    p = HERE / "article.html"
    p.write_text(html)
    return p


def make_pdf() -> Path:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer

    p = HERE / "paper.pdf"
    doc = BaseDocTemplate(str(p), pagesize=letter, title=TITLE)
    w, h = letter
    m, gap = 54, 18
    colw = (w - 2 * m - gap) / 2
    frames = [Frame(m, m, colw, h - 2 * m, id="l"), Frame(m + colw + gap, m, colw, h - 2 * m, id="r")]
    doc.addPageTemplates([PageTemplate(id="two", frames=frames)])
    body = ParagraphStyle("b", fontName="Times-Roman", fontSize=10, leading=12, firstLineIndent=12)
    head = ParagraphStyle("h", fontName="Times-Bold", fontSize=12, leading=15, spaceBefore=8, spaceAfter=4)
    title = ParagraphStyle("t", fontName="Times-Bold", fontSize=15, leading=18, spaceAfter=10)
    story = [Paragraph(TITLE, title)]
    filler = ("This paragraph adds background so that the columns fill up the page and the layout looks like a "
              "real paper with several paragraphs in every section of the document. ") * 3
    for i, (hname, paras) in enumerate(SECTIONS, 1):
        story.append(Paragraph(f"{i} {hname}" if hname != "References" else "References", head))
        for para in paras:
            story.append(Paragraph(para, body))
        if hname in ("Introduction", "Method"):
            story += [Paragraph(filler, body), Paragraph(filler, body)]
        story.append(Spacer(1, 4))
    doc.build(story)
    return p


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    print(make_html(), make_pdf())
