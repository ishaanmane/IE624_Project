# Annotation cross-check log

Key points for the 24 test documents were drafted by Qwen3-8B (Gemini was unavailable). Team members reviewed 9 of them by hand.
All 24 were then cross-checked by Claude Opus 5.5 against the extracted source text: every key point against its cited paragraphs, every number against the source, and the choice of points against what the document emphasises.

## Summary

- Documents changed: 20 of 24
- Major errors fixed (key point factually wrong or contradicted by the source): 13
- Minor fixes (missing qualifier, wrong or excess citations, duplicate point, overstated wording): 30
- Human-reviewed documents: 9 of 24. Major errors that survived human review: 6 (in 4 documents)

## Error patterns

1. **Merged tables in PDFs.** Side-by-side tables were extracted as one row of numbers, so the drafting LLM attached numbers to the wrong benchmark (RAG: BART's Jeopardy BLEU-1 read as NQ exact match, FEVER accuracy read as MS-MARCO. Self-RAG: biography FactScore read as ASQA. Toolformer: ASDiv score read as a MAWPS improvement). This is the same failure mode our pipeline's number checks target.
2. **Meaning reversed.** RAG index hot-swapping (an advantage) became a limitation. LoRA 'freezes the pre-trained weights' became 'without freezing'.
3. **Wrong attribution.** Inter-annotator agreement reported as the metric's accuracy (Ragas). 'SGLang and RadixArk' became 'RadixArk and vLLM'. Talks to raise money reported as money raised (vLLM).
4. **Added claims.** 'Llama 4 is significantly larger and more powerful', 'diffusion is faster than GPT-5 and Gemini', 'early next year'.
5. **Weak point selection.** Duplicate points, generic praise, and side details instead of the core content (e.g. the five workflow patterns in Anthropic's agents post).

Implication for the evaluation: LLM-drafted references need expert checking, and non-expert human review catches far less than expected. Key-point coverage is computed on the corrected set.

## All changes

### paper-rag  (human review: yes, Ishaan)
- **KP0 [minor]** merged method into contribution. Dropped irrelevant cite P24 (Jeopardy data splits)
  - before: The main contribution is introducing RAG models, which combine pre-trained parametric and non-parametric memory for language generation, achieving state-of-the-art results on open-domain QA tasks.
  - after: RAG is a general-purpose fine-tuning recipe that combines a pre-trained seq2seq generator (parametric memory) with a dense vector index of Wikipedia accessed by a pre-trained neural retriever (non-parametric memory), in two formulations: RAG-Sequence and RAG-Token.
- **KP1 [major]** old KP2 misread a merged table: '15.1' is BART's Jeopardy BLEU-1 (Table 2), not NQ exact match
  - before: RAG models work by using a pre-trained retriever to access a dense vector index of Wikipedia and combining it with a pre-trained seq2seq model for generation, with two formulations: RAG-Sequence and RAG-Token.
  - after: RAG sets a new state of the art on all four open-domain QA tasks (Natural Questions, TriviaQA, WebQuestions, CuratedTrec), e.g. RAG-Sequence reaches 44.5 exact match on Natural Questions.
- **KP2 [major]** old KP4: '89.5% on MS-MARCO' is actually FEVER-2 accuracy (merged table) and '90.6%' does not appear in the paper
  - before: RAG-Token achieves 44.1% Exact Match (EM) on Natural Questions (NQ), outperforming parametric-only models like BART (15.1%) and task-specific retrieve-and-extract architectures.
  - after: In human evaluation of Jeopardy question generation, RAG was judged more factual than BART in 42.7% of cases versus 7.1% for BART.
- **KP3 [minor]** new point replacing a duplicate
  - before: A key limitation is that RAG relies on a fixed document index, which means it cannot update its world knowledge without retraining or replacing the non-parametric memory.
  - after: On FEVER fact verification, RAG comes within 4.3% of state-of-the-art pipeline models without needing intermediate retrieval supervision.
- **KP4 [major]** old KP3 stated the OPPOSITE of the paper (claimed RAG cannot update knowledge without retraining. The paper shows index hot-swapping as an advantage)
  - before: RAG models generate more specific, diverse, and factual language than parametric-only baselines, with RAG-Token achieving 89.5% on the MS-MARCO task and 90.6% on the FVR-2 task.
  - after: RAG's knowledge can be updated without retraining by swapping its document index: with matched indices it answers 70% (2016) and 68% (2018) of world-leader questions correctly, versus 12% and 4% with mismatched indices.

### paper-lora  (human review: yes, Rijin)
- **KP0 [minor]** added the comparison condition
  - before: LoRA is a parameter-efficient adaptation method that reduces the number of trainable parameters by 10,000 times and GPU memory usage by 3 times compared to full fine-tuning.
  - after: Compared with GPT-3 175B fine-tuned with Adam, LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times.
- **KP1 [major]** old KP1 said LoRA trains 'without freezing the pre-trained weights', the opposite of the method (passed human review)
  - before: LoRA injects low-rank decomposition matrices into each layer of the Transformer architecture, allowing for efficient training without freezing the pre-trained weights.
  - after: LoRA freezes the pre-trained model weights and injects trainable low-rank decomposition matrices (W + BA, rank r much smaller than d) into each layer of the Transformer.
- **KP4 [minor]** made the condition precise
  - before: LoRA has limitations in batch processing different tasks with varying A and B matrices in a single forward pass, which can increase inference latency if not handled carefully.
  - after: A limitation: if A and B are merged into W to avoid extra latency, inputs for different tasks with different A and B cannot easily be batched in one forward pass.

### paper-qlora  (human review: no)
- **KP0 [minor]** removed irrelevant cite P12 (generic quantization background) from all points
- **KP1 [minor]** removed P12
- **KP2 [minor]** removed P6/P12
- **KP3 [minor]** removed P12
- **KP4 [minor]** old text implied Guanaco is biased. The paper reports lower bias than raw models and flags only the limited evaluation
  - before: The study highlights limitations in current chatbot benchmarks and the need for more reliable evaluation methods, as well as the potential for bias in model outputs.
  - after: Limitations: evaluation covers MMLU, the Vicuna benchmark and the OA benchmark but not BigBench, RAFT or HELM, and only a limited responsible-AI (bias) evaluation of Guanaco was done.

### paper-ragas  (human review: no)
- **KP1 [minor]** trimmed 17 cited paragraphs to the 5 that define the three metrics
- **KP2 [major]** old KP2 reported the 95%/90% agreement BETWEEN THE TWO HUMAN ANNOTATORS as Ragas's agreement with humans
  - before: Ragas achieves high agreement with human annotators, with 95% agreement for faithfulness and 90% for answer relevance, as shown in the WikiEval dataset.
  - after: On the WikiEval dataset, Ragas agrees with human judgements with accuracy 0.95 for faithfulness, 0.78 for answer relevance and 0.70 for context relevance.
- **KP3 [minor]** trimmed cites, added baseline numbers
  - before: Ragas outperforms baseline methods like GPT Score and GPT Ranking, with higher accuracy in faithfulness (0.95) and answer relevance (0.78) compared to the baselines.
  - after: Ragas aligns better with human judgements than two ChatGPT baselines: GPT Score (0.72 / 0.52 / 0.63) and GPT Ranking (0.54 / 0.40 / 0.52).
- **KP4 [minor]** trimmed cites

### paper-cot  (human review: no)
- **KP0 [minor]** removed loosely related cites
- **KP1 [minor]** restored the qualifier 'with a verifier'
  - before: Chain-of-thought prompting enables PaLM 540B to achieve state-of-the-art accuracy on the GSM8K benchmark with just eight chain-of-thought exemplars, surpassing even finetuned GPT-3.
  - after: Prompting PaLM 540B with just eight chain-of-thought exemplars achieves state-of-the-art accuracy on the GSM8K math word problem benchmark, surpassing even fine-tuned GPT-3 with a verifier.
- **KP2 [minor]** removed P13
- **KP3 [minor]** sports result is vs an unaided sports enthusiast, not prior state of the art
  - before: Chain-of-thought prompting leads to strong performance improvements on commonsense reasoning tasks, with PaLM 540B outperforming prior state of the art on StrategyQA and sports understanding.
  - after: With chain-of-thought prompting, PaLM 540B outperforms the prior state of the art on StrategyQA (75.6% vs 69.4%) and an unaided sports enthusiast on sports understanding (95.4% vs 84%).
- **KP4 [minor]** old KP4 overstated annotation cost (paper: minimal for few-shot, could be prohibitive only for fine-tuning). Replaced with the paper's main stated limitations
  - before: The effectiveness of chain-of-thought prompting is limited by the need for manual annotation of exemplars, which can be costly and time-consuming, especially for finetuning.
  - after: Limitations: there is no guarantee of correct reasoning paths, and because chain-of-thought reasoning only emerges at large model scale it is costly to serve in real-world applications.

### paper-react  (human review: yes, Vishwas)
- **KP3 [major]** old KP3 said ReAct lags 'due to hallucination issues in CoT' (wrong causal link)
  - before: ReAct outperforms chain-of-thought (CoT) reasoning on Fever but slightly lags behind on HotpotQA due to hallucination issues in CoT.
  - after: ReAct outperforms chain-of-thought on FEVER (60.9 vs 56.3) but slightly lags it on HotpotQA (27.4 vs 29.4). Hallucination is the main failure mode of chain-of-thought (56% of its failures), while ReAct stays grounded in retrieved facts.

### paper-selfrag  (human review: no)
- **KP1 [minor]** old text generalised to 'reasoning'. The paper names specific tasks
  - before: SELF-RAG outperforms ChatGPT and retrieval-augmented models on Open-domain QA, reasoning, and fact verification tasks with significant gains in factuality and citation accuracy.
  - after: Self-RAG substantially outperforms supervised fine-tuned LLMs on all tasks and even outperforms ChatGPT on PubHealth, PopQA, biography generation and ASQA (ROUGE and MAUVE).
- **KP2 [major]** old KP2 attributed the 81.2 FactScore to ASQA. By the table's column order it is biography generation
  - before: SELF-RAG achieves an 81.2% FactScore on the ASQA task, outperforming all non-proprietary models and even ChatGPT in citation precision.
  - after: Self-RAG 7B reaches a FactScore of 81.2 on biography generation, and on ASQA it even outperforms ChatGPT in citation precision.

### paper-toolformer  (human review: no)
- **KP1 [minor]** old text said it outperforms GPT-3 generally. GPT-3 is better on QA
  - before: Toolformer improves zero-shot performance significantly, outperforming much larger models like GPT-3 on various tasks, with results competitive with larger models.
  - after: Toolformer achieves substantially better zero-shot performance across many tasks, often competitive with much larger models: it beats OPT (66B) and GPT-3 (175B) on the LAMA and math benchmarks, though GPT-3 stays ahead on question answering.
- **KP2 [major]** old KP2 called 40.4 a 'MAWPS improvement'. 40.4 is the ASDiv score and MAWPS is 44.0. Also re-cited 11.7 to the right paragraph
  - before: Toolformer achieves a 11.7-point improvement over the best baseline on the SQuAD subset, and a 40.4-point improvement on the MAWPS benchmark.
  - after: Toolformer improves on the best same-size baseline by 11.7, 5.2 and 18.6 points on the LAMA subsets SQuAD, Google-RE and T-REx, and scores 44.0 on MAWPS versus 19.8 for GPT-3 (175B).

### blog-anthropic-contextual  (human review: yes, Ishaan)
- **KP0 [minor]** kept the headline numbers in one place
  - before: Contextual Retrieval improves RAG by combining contextual embeddings and BM25 to reduce retrieval failures by 49% and 67% when combined with reranking.
  - after: Contextual Retrieval, made of Contextual Embeddings and Contextual BM25, reduces failed retrievals by 49%, and by 67% when combined with reranking.
- **KP2 [minor]** removed unrelated cite P34
  - before: Contextual Embeddings reduced the top-20-chunk retrieval failure rate from 5.7% to 3.7%, while combining with Contextual BM25 reduced it further to 2.9%.
  - after: Contextual Embeddings alone cut the top-20 retrieval failure rate by 35% (5.7% to 3.7%). Adding Contextual BM25 cuts it by 49% (to 2.9%).
- **KP3 [major]** old KP3 called the 67% an 'additional' reduction (it is the total vs the 5.7% baseline) and repeated KP0. Replaced with the cost point
  - before: Reranking improves performance by reducing the top-20-chunk retrieval failure rate by an additional 67%, bringing it down to 1.9%.
  - after: With prompt caching the document is cached once, so generating the chunk contexts costs about $1.02 per million document tokens.

### blog-anthropic-agents  (human review: yes, Ishaan)
- **KP2 [minor]** old KP2 (SWE-bench line from the appendix, 11 cites) was a side detail. The five patterns are the core content
  - before: The article highlights that agents can solve real GitHub issues in the SWE-bench Verified benchmark based on pull request descriptions alone, demonstrating their effectiveness in coding tasks.
  - after: The post describes five workflow patterns: prompt chaining, routing, parallelization, orchestrator-workers and evaluator-optimizer.

### blog-vllm  (human review: yes, Ishaan)
- No issues found.

### blog-hf-moe  (human review: no)
- **KP4 [minor]** source says 'good starting point', not 'optimal'
  - before: MoEs require careful management of expert capacity and routing to balance load and communication costs, with a recommended capacity factor of 1.25 for optimal performance.
  - after: Expert capacity trades quality against communication and memory cost. Top-2 routing with a 1.25 capacity factor and one expert per core is suggested as a good starting point.

### blog-hf-4bit-qlora  (human review: no)
- **KP3 [minor]** old KP3 misread 'small high-quality dataset'. Replaced with the blog's own contribution (the integration)
  - before: QLoRA allows training on smaller datasets and smaller models than previous state-of-the-art methods, achieving state-of-the-art results.
  - after: The 4-bit method is integrated into Hugging Face transformers through bitsandbytes: a model is loaded in 4-bit by passing load_in_4bit=True to from_pretrained.

### blog-google-specdec  (human review: yes, Ishaan)
- No issues found.

### blog-google-speccascades  (human review: no)
- **KP3 [minor]** old KP3 duplicated KP2 (same paragraph, same claim)
  - before: On a standard quality-versus-efficiency graph, speculative cascades consistently provide better trade-offs, generating more tokens per call to the larger model for the same quality level as speculative decoding.
  - after: Standard cascades are sequential: if the small model is not confident, the time spent waiting for it is wasted before the large model starts from scratch.

### blog-google-dflash-tpu  (human review: no)
- No issues found.

### news-ollama-65m  (human review: yes, Ishaan)
- No issues found.

### news-reflection-2b  (human review: no)
- **KP2 [minor]** article says 'next year', not 'early next year'
  - before: The company aims to release a frontier language model trained on 'tens of trillions of tokens' by early next year.
  - after: The company has secured a compute cluster and hopes to release a frontier language model next year trained on 'tens of trillions of tokens'.

### news-arcee-trinity  (human review: yes, Vishwas)
- **KP1 [minor]** removed the text-only limitation duplicated in KP4
  - before: Trinity performs competitively with Llama on coding and math tasks, but lacks multi-modal support and is still in preview with limited post-training.
  - after: In base-model benchmarks the Trinity preview largely holds its own against Llama and in some cases slightly beats it on coding, math, common sense, knowledge and reasoning.

### news-arcee-thinking  (human review: no)
- **KP2 [major]** old KP2 added that Llama 4 is 'significantly larger and more powerful', which the article does not say
  - before: Trinity Large Thinking performs comparably to top open-source models but is not a direct competitor to Meta's Llama 4, which is significantly larger and more powerful.
  - after: Per the benchmarks Arcee shared, Trinity Large Thinking is comparable to some other top open-source models, but it is not a head-to-head threat to Meta's Llama 4.

### news-radixark-sglang  (human review: no)
- **KP1 [major]** old KP1 swapped the entity (said 'RadixArk and vLLM'. The article says 'SGLang and RadixArk')
  - before: Both RadixArk and vLLM focus on optimizing AI inference processing, which significantly reduces server costs for AI services, with tools like SGLang and vLLM gaining substantial popularity.
  - after: SGLang and RadixArk focus on optimizing inference so models run faster on the same hardware, and inference is a large share of AI server costs.
- **KP3 [major]** old KP3 said vLLM 'has raised' $160M. The article reports talks only, disputed by vLLM
  - before: vLLM, another open-source project turned startup, is reportedly valued at $1 billion and has raised over $160 million in funding, with Andreessen Horowitz leading the investment.
  - after: vLLM has also turned into a company, reportedly in talks to raise upwards of $160 million at about a $1 billion valuation led by Andreessen Horowitz, which vLLM's co-founder called factually inaccurate.

### news-river-ai  (human review: no)
- **KP3 [minor]** added the qualifier that the plan comes from a job posting
  - before: River AI plans to develop a custom system-on-chip with an onboard machine learning accelerator and a compiler for PyTorch-based models.
  - after: A job posting indicates River AI plans a custom system-on-chip with an onboard machine learning accelerator, plus a compiler that turns PyTorch models into a form that runs on it.

### news-inception-50m  (human review: no)
- **KP1 [major]** old KP1 claimed diffusion is faster than GPT-5 and Gemini. The article only contrasts architectures
  - before: Diffusion models generate outputs through iterative refinement, offering faster and more efficient performance compared to traditional auto-regression models like GPT-5 and Gemini.
  - after: Unlike autoregressive models such as GPT-5 and Gemini, which predict one token at a time, diffusion models refine the whole response iteratively. Ermon says this helps with latency and compute cost.
- **KP4 [minor]** old KP4 hedge not stated in the article. Replaced with the product release
  - before: While diffusion models show promise in efficiency and speed, they are still being evaluated for their performance in text-based applications compared to established auto-regression models.
  - after: Alongside the funding, Inception released a new version of its Mercury model for software development, already integrated into tools such as ProxyAI, Buildglare and Kilo Code.

### news-infoq-contextual  (human review: no)
- **KP4 [minor]** old KP4 was generic praise rather than a fact
  - before: Contextual Retrieval sets a new precedent for intelligent AI handling of information, potentially leading to more autonomous and context-aware systems.
  - after: Adding a reranking step reduces retrieval errors by up to 67%.
