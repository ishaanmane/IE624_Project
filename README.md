# Grounded Shorts: agentic generation of evidence-grounded social media content

IE624 Generative and Agentic AI · Course project · Rijin Raj (25M1519), Ishaan Mane (25M1522), Vishwas Singh (25M1524)

The system turns an article, webpage or research paper into a 45-60 s vertical video (YouTube Shorts / Instagram
Reels) with narration, captions and an on-screen citation for every fact, plus YouTube, Instagram and LinkedIn posts.
Every factual claim is tied to an exact span of the source, checked by code and by an LLM verifier, and repaired in a
bounded loop before anything is written. A human approves the result before an export package is produced.

Research question: **does retrieval plus claim verification improve factual faithfulness over direct
article-to-content generation, and at what cost?** We compare three variants with the same model and prompts:

| Variant | Evidence given to the writer | Verification |
|---|---|---|
| **A** Full article | whole article (paragraph ids), up to 24k tokens | none |
| **B** RAG | planner questions → hybrid retrieval → evidence pack (≤10 chunks) | none |
| **C** RAG + verify | as B | code + LLM verification, ≤2 revise/retrieve rounds, surface check, 1 fix round |

## 1. Pipeline

```mermaid
flowchart LR
  S[URL / PDF] --> X[Extract<br>sections, pages, ¶ ids] --> I[Chunk + index<br>FAISS + BM25]
  I --> P[Planner<br>retrieval questions] --> R[Retrieve<br>RRF fusion] --> D[Writer<br>claims + quotes]
  D --> V{Verify<br>code + LLM}
  V -- failing & round<2 --> F[Controller<br>re-cite / retrieve / narrow / drop] --> V
  V -- done --> K[Keep supported<br>flag the rest] --> W[Writer<br>script + posts] --> C{Surface check<br>numbers ⊂ claims}
  C -- issues --> FX[Fix once] --> C
  C --> M[Kokoro TTS + renderer] --> H[Preview + human approval] --> E[Export package]
```

| Step | What happens | Code |
|---|---|---|
| Extract | trafilatura XML (HTML) or pdfplumber (PDF: two-column detection, header/footer removal, de-hyphenation, LaTeX indent paragraphs). Paragraph ids `P1..`, section, page. Text after *References* is dropped and logged. | `grounded/extract.py` |
| Chunk | Section-aware chunks of ≤400 tokens made of whole paragraphs, each keeps its paragraph ids; embedded with a `title > section` header. | `grounded/chunk.py` |
| Index | Qwen3-Embedding-0.6B (Ollama, instruction-prefixed queries) in FAISS `IndexFlatIP` + BM25, fused with reciprocal rank fusion (k=60). Restricted to the submitted document. | `embed.py`, `retrieve.py` |
| Plan | Planner sees title, lead and headings only and writes 4-6 questions (contribution, method, results, comparison, limitation). Evidence pack = lead chunk + round-robin top hits, in document order. | `agents.py`, `graph.py` |
| Draft | Writer produces the **shared factual plan**: 4-7 atomic claims, each with evidence ids and a verbatim quote. | `prompts.py` |
| Verify | Code: ids exist, quote is an exact span of the cited evidence, every number is in the cited evidence or a valid derivation (difference, ratio, relative change). It catches the 80%→84% "4%" vs "4 percentage points" error. LLM verifier checks entity, numbers, comparisons and qualifiers. | `checks.py`, `numbers.py` |
| Revise | Per failing claim the controller picks an action from the feedback: **re-cite** (number exists elsewhere), **retrieve** (new query = the claim), **narrow** (contradiction), or the reviser **drops** it. At most 2 rounds. Unresolved claims are removed and flagged for review. | `graph.py::n_revise` |
| Write | Script (hook → 3-5 fact scenes → outro) and platform posts from accepted claims only. Source link and hashtags are added by code. | `agents.py`, `package.py` |
| Surface check | Every number in narration, on-screen text, titles and posts must come from an accepted claim; stat scenes must show a claim number; length and style checks. One targeted fix round. | `checks.py::check_surface` |
| Media | Numbers spelled out for speech, Kokoro per scene, speed fitted to 45-58 s, PIL frames → ffmpeg H.264 1080×1920@30, loudness-normalised AAC, burned captions + `.srt`, citation chip per scene. | `grounded/media/` |
| Review | `preview.html` (claims → quotes → locations, verdicts, revision history, posts) or the Streamlit app. `approve` refuses runs with flagged claims unless explicitly accepted, then writes `export.zip`. | `package.py`, `app.py` |

All LLM roles use the same local model sequentially (Qwen3-4B-Instruct-2507, Q4_K_M, via Ollama, temperature 0.2,
seed 7, JSON-schema constrained output). Each run writes `runs/<stamp>_<doc>_<variant>/` with `events.jsonl`
(every LLM call with tokens and latency, every node timing, passages, drafts, verdicts, revisions), `result.json`,
`video.mp4`, `subtitles.srt`, `preview.html`.

## 2. Setup (Ubuntu, RTX 5060 Ti 16 GB)

```bash
cd ~/workspace/ie624_project
bash setup.sh            # venv, requirements, Kokoro (reuses an existing Kokoro venv if found), Ollama models, tests
source .venv/bin/activate
nano .env                # GEMINI_API_KEY=... (only for the Gemini judge)
python -m grounded doctor
```

Models pulled by `setup.sh`: `qwen3:4b-instruct-2507-q4_K_M` (writer/planner/verifier), `qwen3-embedding:0.6b`,
`qwen3:8b` (local judge). If a tag is not available in your Ollama version, use `qwen3:4b` (the code sends
`think: false`) and set `embed.provider: st` to load the embedding model through sentence-transformers.

## 3. Make one video

```bash
python -m grounded make https://arxiv.org/abs/2106.09685            # variant C, with video
python -m grounded make https://huggingface.co/blog/moe --variant B --no-video
python -m grounded make tests/fixtures/paper.pdf --mock               # no GPU: rule-based mock LLM
xdg-open runs/<run>/preview.html
python -m grounded approve runs/<run> --by "Gami Sama"                # -> runs/<run>/export.zip
streamlit run app.py                                                 # demo UI
```

## 4. Reproduce the evaluation

Documents: `eval/docs.yaml` — 24 held-out (8 arXiv papers, 8 technical blogs, 8 tech news) and 6 development
documents. Related stories are kept in the same split.

```bash
python eval/fetch_docs.py                                   # -> data/docs/*.json
python eval/annotate.py --judge gemini                      # draft 5 key points + evidence ¶ per doc
#   team reviews data/annotations/<id>.md, edits <id>.json, sets "reviewed": true
python eval/run_variants.py --split dev                     # tune prompts/settings on dev only
git tag frozen-v1                                           # freeze config.yaml + grounded/prompts.py
python eval/run_variants.py --split test                    # A, B, C on 24 docs
python eval/judge.py --split test --judges qwen3-8b gemini --extractor qwen3-8b
python eval/retrieval_eval.py --split test
python eval/human_eval.py make --docs 6 --claims 60         # blinded sheets for 2 raters
#   rater1_*.csv and rater2_*.csv filled independently
python eval/human_eval.py score
python eval/analyze.py --split test                         # -> results/summary/main/test/summary.md + figures
```

Ablation (retrieval mode): `python eval/run_variants.py --split test --variants B C --tag bm25 --retrieval-mode bm25`
then `judge.py --tag bm25` and `analyze.py --tag bm25`.

### Metrics

| Metric | Definition |
|---|---|
| Faithfulness | supported / all atomic claims extracted from the full visible content (title, narration, on-screen text, posts). Claims are extracted once, and every judge labels the same list (supported / contradicted / not found) against the article. |
| Unsupported claims | contradicted + not found per output (absolute count, so deleting content is not rewarded) |
| Citation correctness | share of the writer's claims whose *cited* evidence supports them |
| Key-point coverage | annotated key points conveyed: yes = 1, partial = 0.5; failed jobs count as 0 |
| Number traceability | share of numbers in the content that appear in the source (code, no LLM) |
| Retrieval | Recall@k and MRR with annotated key points as queries (BM25 / dense / hybrid), and evidence-pack recall of B/C. Labels are incomplete, so these are lower bounds. |
| Cost | wall-clock latency, LLM calls, prompt/output tokens, revision rounds, schema retries, peak GPU memory (whole GPU via `nvidia-smi`, includes models Ollama keeps loaded) |
| Human | 2 raters, blinded: factual support, clarity, platform fit (1-5) on 18 outputs; 60 claims labelled to check the judges (Cohen's kappa) |

Statistics: mean with 95% bootstrap CI (5000 resamples), paired differences on the same documents with a paired
bootstrap CI and Wilcoxon signed-rank p. With 24 documents this is an exploratory, course-scale study.

## 5. Changes from the pre-project proposal

| Proposal | Implemented | Why |
|---|---|---|
| Remotion renderer | PIL + ffmpeg template renderer | self-contained Python, testable without a browser; same scene-template idea |
| OpenClaw interface | Streamlit review/approval UI | time; OpenClaw stays future work |
| QLoRA writer adapter (variant D) | not run | needs reviewed training scripts; future work |
| Automated judge | two judges (local Qwen3-8B, Gemini) on identical claim lists + human check | reduces correlated writer/judge errors |
| LinkedIn + captions | YouTube title/description, Instagram caption, LinkedIn post, SRT | as proposed |

## 6. Licences

Code in this repo: MIT. LangGraph: MIT. Qwen3 models: Apache-2.0. Kokoro-82M: Apache-2.0. Inter font: OFL-1.1
(`assets/fonts/LICENSE-Inter.txt`). ffmpeg: LGPL/GPL depending on the build. Source articles belong to their
authors. Extracted source text is not committed (`data/docs/`, `results/runs/` are git-ignored).

## 7. Limitations

Extraction errors (tables, equations, figure-heavy pages), missed evidence, correlated errors when the same small
model writes and verifies, LLM-drafted key points (reviewed by the team), a small evaluation set, and judges that
can themselves be wrong. Support means faithfulness to the article, not that the article is correct.

## 8. Layout

```
grounded/          pipeline package (extract, chunk, embed, retrieve, llm, prompts, checks, numbers, agents, graph, media, package, cli)
eval/              docs.yaml + fetch, annotate, run_variants, judge, retrieval_eval, human_eval, analyze
app.py             Streamlit demo
tests/             fixtures generator + tests (python tests/test_core.py)
config.yaml        all settings (freeze before the held-out run)
assets/fonts/      Inter (OFL)
```
