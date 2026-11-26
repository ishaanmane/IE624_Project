# Contextual retrieval in AI systems

https://www.anthropic.com/engineering/contextual-retrieval

Edit blog-anthropic-contextual.json, then set "reviewed": true.

## KP0: Contextual Retrieval improves RAG by combining contextual embeddings and BM25 to reduce retrieval failures by 49% and 67% when combined with reranking.
- **P3** (Introduction): In this post, we outline a method that dramatically improves the retrieval step in RAG. The method is called “Contextual Retrieval” and uses two sub-techniques: Contextual Embeddings and Contextual BM25. This method can reduce the number of failed retrievals by 49% and, when combined with reranking, by 67%. These represent significant improvements in retrieval accuracy, which directly translates to better performance in downstream tasks.
- **P32** (Performance improvements): Contextual Embeddings reduced the top-20-chunk retrieval failure rate by 35% (5.7% → 3.7%). • Combining Contextual Embeddings and Contextual BM25 reduced the top-20-chunk retrieval failure rate by 49% (5.7% → 2.9%).
- **P40** (Performance improvements): Specifically, we found that Reranked Contextual Embedding and Contextual BM25 reduced the top-20-chunk retrieval failure rate by 67% (5.7% → 1.9%).

## KP1: Contextual Retrieval works by adding chunk-specific context before embedding and indexing, enhancing semantic understanding and exact matches.
- **P21** (Introducing Contextual Retrieval): Contextual Retrieval solves this problem by prepending chunk-specific explanatory context to each chunk before embedding (“Contextual Embeddings”) and creating the BM25 index (“Contextual BM25”).
- **P25** (Implementing Contextual Retrieval): The resulting contextual text, usually 50-100 tokens, is prepended to the chunk before embedding it and before creating the BM25 index.
- **P27** (Implementing Contextual Retrieval): If you’re interested in using Contextual Retrieval, you can get started with our cookbook.

## KP2: Contextual Embeddings reduced the top-20-chunk retrieval failure rate from 5.7% to 3.7%, while combining with Contextual BM25 reduced it further to 2.9%.
- **P32** (Performance improvements): Contextual Embeddings reduced the top-20-chunk retrieval failure rate by 35% (5.7% → 3.7%). • Combining Contextual Embeddings and Contextual BM25 reduced the top-20-chunk retrieval failure rate by 49% (5.7% → 2.9%).
- **P34** (Implementation considerations): Chunk boundaries: Consider how you split your documents into chunks. The choice of chunk size, chunk boundary, and chunk overlap can affect retrieval performance1. • Embedding model: Whereas Contextual Retrieval improves performance across all embedding models we tested, some models may benefit more than others. We found Gemini and Voyage embeddings to be particularly effective. • Custom contextualizer prompts: While the generic prompt we provided works well, you may be able to achieve even better results with prompts tailored to your specific domain or use case (for example, including a gloss

## KP3: Reranking improves performance by reducing the top-20-chunk retrieval failure rate by an additional 67%, bringing it down to 1.9%.
- **P40** (Performance improvements): Specifically, we found that Reranked Contextual Embedding and Contextual BM25 reduced the top-20-chunk retrieval failure rate by 67% (5.7% → 1.9%).
- **P38** (Further boosting performance with Reranking): Perform initial retrieval to get the top potentially relevant chunks (we used the top 150); • Pass the top-N chunks, along with the user's query, through the reranking model; • Using a reranking model, give each chunk a score based on its relevance and importance to the prompt, then select the top-K chunks (we used the top 20); • Pass the top-K chunks into the model as context to generate the final result.

## KP4: Contextual Retrieval requires careful implementation, including chunk size, embedding models, and reranking strategies, with trade-offs between performance and cost.
- **P34** (Implementation considerations): Chunk boundaries: Consider how you split your documents into chunks. The choice of chunk size, chunk boundary, and chunk overlap can affect retrieval performance1. • Embedding model: Whereas Contextual Retrieval improves performance across all embedding models we tested, some models may benefit more than others. We found Gemini and Voyage embeddings to be particularly effective. • Custom contextualizer prompts: While the generic prompt we provided works well, you may be able to achieve even better results with prompts tailored to your specific domain or use case (for example, including a gloss
- **P41** (Cost and latency considerations): One important consideration with reranking is the impact on latency and cost, especially when reranking a large number of chunks. Because reranking adds an extra step at runtime, it inevitably adds a small amount of latency, even though the reranker scores all the chunks in parallel. There is an inherent trade-off between reranking more chunks for better performance vs. reranking fewer for lower latency and cost. We recommend experimenting with different settings on your specific use case to find the right balance.
