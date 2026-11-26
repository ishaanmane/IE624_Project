# Results (test split, tag `main`)

## Cost and process

| Variant | Docs | Failed | Latency s | LLM calls | Prompt tok | Output tok | Revision rounds | Claims kept | Claims flagged | Numbers traced to claims | Schema retries | Peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A Full article | 24 | 0 | 17.1 | 3.0 | 7276 | 1496 | 0.00 | 5.7 | 0.0 | 87.5% | 0 | 8722 |
| B RAG | 24 | 0 | 14.9 | 4.0 | 4003 | 1555 | 0.00 | 5.8 | 0.0 | 79.2% | 0 | 8722 |
| C RAG + verify | 24 | 1 | 31.5 | 27.0 | 16460 | 3221 | 1.43 | 4.7 | 0.8 | 91.3% | 2 | 8722 |

## Quality, judge `gemma3-12b`

| Metric | A Full article | B RAG | C RAG + verify |
|---|---|---|---|
| Faithfulness (supported / all claims) | 80.7% [71.9%, 88.4%] | 82.4% [76.7%, 87.8%] | 89.0% [84.9%, 92.8%] |
| Unsupported claims per output | 3.71 [2.12, 5.58] | 3.50 [2.29, 4.75] | 1.83 [1.22, 2.43] |
| Citation correctness | 63.1% [45.4%, 79.5%] | 73.3% [63.5%, 82.2%] | 79.9% [71.0%, 88.0%] |
| Key-point coverage | 59.2% [52.9%, 65.4%] | 55.8% [48.8%, 62.5%] | 53.3% [45.8%, 60.4%] |
| Numbers found in source | 97.3% [93.7%, 100.0%] | 96.9% [94.2%, 99.0%] | 99.5% [98.4%, 100.0%] |
| Claims per output | 18.21 [15.29, 21.50] | 18.54 [15.75, 21.54] | 15.58 [13.04, 18.17] |

Paired differences (same documents), mean [95% CI], Wilcoxon p:

| Metric | B − A | C − B | C − A |
|---|---|---|---|
| Faithfulness (supported / all claims) | 1.6% [-6.8%, 10.5%] p=0.852 | 6.6% [0.1%, 13.6%] p=0.094 | 8.6% [-0.3%, 18.8%] p=0.186 |
| Unsupported claims per output | -0.21 [-2.25, 1.71] p=0.886 | -1.61 [-3.04, -0.35] p=0.037 | -1.96 [-4.26, -0.04] p=0.152 |
| Citation correctness | 10.2% [-10.9%, 33.0%] p=0.444 | 7.8% [-5.5%, 20.3%] p=0.186 | 14.1% [-6.7%, 35.8%] p=0.193 |
| Key-point coverage | -3.3% [-10.4%, 4.2%] p=0.315 | -2.5% [-7.9%, 2.9%] p=0.194 | -5.8% [-15.0%, 2.1%] p=0.156 |
| Numbers found in source | -0.5% [-2.5%, 1.3%] p=0.465 | 2.8% [0.6%, 5.6%] p=0.043 | 2.5% [0.0%, 6.0%] p=0.109 |

By category (faithfulness / coverage):

| Category | A Full article | B RAG | C RAG + verify |
|---|---|---|---|
| blog | 79.0% / 61.3% | 88.1% / 60.0% | 92.4% / 56.2% |
| news | 88.5% / 67.5% | 80.3% / 66.2% | 84.4% / 60.0% |
| paper | 74.8% / 48.8% | 78.8% / 41.2% | 90.6% / 43.8% |

## Quality, judge `qwen3-8b`

| Metric | A Full article | B RAG | C RAG + verify |
|---|---|---|---|
| Faithfulness (supported / all claims) | 84.2% [80.1%, 87.9%] | 84.6% [80.7%, 87.9%] | 85.9% [82.3%, 89.0%] |
| Unsupported claims per output | 2.83 [2.08, 3.67] | 2.67 [2.08, 3.29] | 2.17 [1.74, 2.65] |
| Citation correctness | 55.6% [38.8%, 72.2%] | 78.9% [74.3%, 83.7%] | 78.5% [68.4%, 87.2%] |
| Key-point coverage | 62.1% [53.8%, 70.0%] | 55.4% [46.7%, 63.7%] | 50.4% [41.2%, 58.8%] |
| Numbers found in source | 97.3% [93.7%, 100.0%] | 96.9% [94.3%, 99.0%] | 99.5% [98.4%, 100.0%] |
| Claims per output | 18.21 [15.25, 21.46] | 18.54 [15.67, 21.62] | 15.58 [13.04, 18.17] |

Paired differences (same documents), mean [95% CI], Wilcoxon p:

| Metric | B − A | C − B | C − A |
|---|---|---|---|
| Faithfulness (supported / all claims) | 0.4% [-3.8%, 4.7%] p=0.989 | 1.5% [-2.8%, 6.0%] p=0.638 | 2.1% [-2.5%, 6.3%] p=0.170 |
| Unsupported claims per output | -0.17 [-1.21, 0.79] p=0.833 | -0.48 [-1.17, 0.17] p=0.142 | -0.74 [-1.70, 0.22] p=0.237 |
| Citation correctness | 23.3% [9.0%, 38.0%] p=0.015 | -0.3% [-11.1%, 10.4%] p=0.948 | 20.4% [0.6%, 41.7%] p=0.153 |
| Key-point coverage | -6.7% [-16.7%, 2.5%] p=0.242 | -5.0% [-12.9%, 2.5%] p=0.190 | -11.7% [-22.9%, -1.2%] p=0.044 |
| Numbers found in source | -0.5% [-2.5%, 1.4%] p=0.465 | 2.8% [0.6%, 5.8%] p=0.043 | 2.5% [0.0%, 6.0%] p=0.109 |

By category (faithfulness / coverage):

| Category | A Full article | B RAG | C RAG + verify |
|---|---|---|---|
| blog | 85.6% / 53.8% | 87.1% / 60.0% | 89.6% / 48.7% |
| news | 82.8% / 72.5% | 83.2% / 67.5% | 81.2% / 60.0% |
| paper | 84.3% / 60.0% | 83.5% / 38.8% | 87.0% / 42.5% |

## Judge agreement

`gemma3-12b` vs `qwen3-8b` on 1256 identical claims: raw agreement 79.8%, Cohen's kappa 0.26.


## Retrieval (annotated key points as queries)

| Mode | MRR | recall@1 | recall@3 | recall@5 | recall@10 | Queries |
|---|---|---|---|---|---|---|
| bm25 | 0.93 | 65.5% | 92.9% | 97.2% | 98.5% | 120 |
| dense | 0.83 | 55.4% | 81.8% | 89.2% | 96.4% | 120 |
| hybrid | 0.89 | 61.2% | 90.0% | 96.0% | 98.8% | 120 |

Evidence pack recall (B): 82.4% of annotated evidence paragraphs over 24 documents.

Evidence pack recall (C): 84.7% of annotated evidence paragraphs over 24 documents.
