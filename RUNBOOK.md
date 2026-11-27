# Run-book to Friday 4 pm

Presentation: 15 min total, so 10 min talk + 5 min demo, then 5 min Q&A. Venue: TCA2I conference room (A91 Eco-Hub, ground floor).

Rough timings on the RTX 5060 Ti with Qwen3-4B Q4: A ≈ 30-45 s, B ≈ 30-45 s, C ≈ 1-2 min per document (text only).
Video render ≈ 1 min. Full test run (24 docs × 3 variants) ≈ 1-1.5 h. Qwen3-8B judging ≈ 1.5-2 h. Run the two judges
as two separate commands in two terminals so they overlap.

## Wednesday night

1. `bash setup.sh` then `source .venv/bin/activate` and `python -m grounded doctor` (all OK except optional items).
2. Smoke test, one real document, all three variants, text only:
   `python -m grounded make https://huggingface.co/blog/moe --variant C --no-video`
   Open `runs/<run>/preview.html`. If the JSON keeps failing, look at `events.jsonl` (`llm_schema_error`).
3. One full video: `python -m grounded make https://arxiv.org/abs/2106.09685` and watch it.
4. `python eval/fetch_docs.py`. Any failures: save the page as PDF into `data/raw/` and point `url:` at it.
5. `python eval/annotate.py --judge qwen3-8b` (Gemini was dropped: timeouts and quota).

## Thursday morning

6. **Annotation review, split three ways (≈10 docs each).** Read `data/annotations/<id>.md`, fix key points and
   paragraph ids in `<id>.json`, set `"reviewed": true` and your name in `"reviewer"`.
7. `python eval/run_variants.py --split dev` → read the 18 previews. Only change prompts/config on dev findings.
8. Freeze: `git add -A && git commit -m "freeze v1" && git tag frozen-v1`. No prompt or config edits after this.

## Thursday afternoon

9. `python eval/run_variants.py --split test`
10. Terminal 1: `python eval/judge.py --split test --judges qwen3-8b --extractor qwen3-8b`
    Terminal 2 (after terminal 1 has written `results/judge/_claims/...` for a few docs, or after it finishes):
    `python eval/judge.py --split test --judges gemma3-12b --extractor qwen3-8b`
11. `python eval/retrieval_eval.py --split test`
12. Optional ablation if time allows: `--tag bm25 --retrieval-mode bm25` for variants B and C.

## Thursday evening

13. `python eval/human_eval.py make --docs 6 --claims 60`. Two raters fill `rater1_*.csv` / `rater2_*.csv`
    independently using `outputs_to_rate.html` (≈60-90 min each). Then `python eval/human_eval.py score`.
14. `python eval/analyze.py --split test` → `results/summary/main/test/summary.md` and PNG figures.
15. Demo videos: render 3 good ones (one paper, one blog, one news) with variant C, plus the same paper with
    variant A for a side-by-side. Keep them in `runs/` so the Streamlit "Past runs" tab works offline.

## Friday morning

16. Send `summary.md` + figures so the report and slides can be filled in.
17. Push to GitHub (lab repo `MLiONS/IE624-Generative-Agentci-AI` or your own) and put the link in the report.
18. Rehearse with a timer. Start the studio on the GPU box: `GROUNDED_PIN=<pin> bash serve.sh` and open the printed
    link on the presentation laptop. Live demo: upload a short blog post, Qwen3-4B, LinkedIn post (about 30 s),
    then a video. If the network or the GPU fails, play the pre-rendered videos from `runs/` (keep copies on the laptop).

## Team split (suggested)

| Role | Owns |
|---|---|
| Runs + demo | setup, dev/test runs, judges, analysis, demo app and videos |
| Retrieval + data | fetch fixes, annotation review (papers), retrieval eval, report sections on method |
| Evaluation + slides | annotation review (blogs/news), human-rating sheets, slides |

Two of the three act as the blinded raters (the person who ran the pipeline should not rate, if possible).
