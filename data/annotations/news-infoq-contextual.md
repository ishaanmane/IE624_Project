# Anthropic Unveils Contextual Retrieval for Enhanced AI Data Handling

https://www.infoq.com/news/2024/09/anthropic-contextual-retrieval/

Edit news-infoq-contextual.json, then set "reviewed": true.

## KP0: Anthropic introduced Contextual Retrieval, a significant advancement in AI systems' interaction with extensive knowledge bases by addressing context loss in RAG systems.
- **P1** (Introduction): Anthropic has announced Contextual Retrieval, a significant advancement in AI systems' interaction with extensive knowledge bases. This technique addresses the challenge of context loss in Retrieval-Augmented Generation (RAG) systems by enriching text chunks with contextual information before embedding or indexing.

## KP1: Contextual Retrieval combines contextual embeddings and modified BM25 (Contextual BM25) to enhance both semantic understanding and exact lexical matching during retrieval.
- **P2** (Introduction): Contextual Retrieval comprises contextual embeddings and Contextual BM25, a modified version of the traditional BM25 algorithm that considers expanded context from embeddings. This dual approach reduces retrieval failures by improving both semantic understanding and exact lexical matching.

## KP2: Contextual Embeddings alone reduced retrieval failures by 35%, and combining them with Contextual BM25 decreased failures by 49%.
- **P3** (Introduction): Performance enhancements include a 35% reduction in retrieval failures using only Contextual Embeddings and a 49% decrease with the integration of Contextual Embeddings and Contextual BM25. Adding a reranking step further reduces errors by up to 67%.

## KP3: Prompt caching in Contextual Retrieval lowers processing costs by caching document chunks and minimizing repetitive processing, optimizing API usage.
- **P4** (Introduction): Anthropic also introduced prompt caching, which significantly lowers processing costs by caching document chunks and minimizing repetitive processing. This feature optimizes API usage by allowing resumption from specific prefixes in prompts, effectively reducing processing time and costs for repetitive tasks or prompts with consistent elements. Additionally, Contextual Retrieval has proven effective across various domains, making it a valuable tool for businesses handling large data sets.

## KP4: Contextual Retrieval sets a new precedent for intelligent AI handling of information, potentially leading to more autonomous and context-aware systems.
- **P12** (Introduction): This methodological innovation sets a precedent for how AI can handle information more intelligently, potentially leading to more autonomous and context-aware AI systems.
