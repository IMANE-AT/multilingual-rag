# Multilingual Hybrid RAG

A Python retrieval-augmented generation agent for a French-language document collection. It reformulates multilingual questions as French search queries and combines semantic retrieval and exact keyword matching before generating an answer in the original language.

## Retrieval and answer pipeline

| Stage | Implementation |
| --- | --- |
| Query reformulation | The Groq-hosted agent is prompted to preserve the user's intent and pass a French search query to its retrieval tool. |
| Semantic retrieval | Jina Embeddings v4 embeds the query with the `retrieval.query` task. ChromaDB ranks passages in the local vector collection. |
| Lexical retrieval | BM25 ranks passages for exact term matches. The index is built in memory from the same ChromaDB collection. |
| Rank fusion | Reciprocal Rank Fusion combines both candidate lists by passage ID. |
| Diversity and relevance | A Jaccard filter removes near-duplicates. Jina Reranker v3 then scores each remaining query–passage pair. |
| Answer generation | Retrieved passages are returned to the Groq agent as tool context. The prompt asks for a grounded answer in the original language and an explicit indication when the context is insufficient. |

## Scoring and ranking

### Semantic retrieval

The query encoder maps a query to a vector. ChromaDB orders indexed passage vectors by the collection's configured distance, with smaller distances ranking first. The source does not set a distance metric explicitly. With the default request for five results and an overfetch factor of four, each first-stage retriever is asked for up to 20 candidates.

### BM25

BM25 rewards matches on distinctive terms, saturates repeated term counts, and normalizes for passage length. A standard expression for the score is

$$
s_{\mathrm{BM25}}(q,d)=
\sum_{t\in q} \operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1(1-b+b\,|d|/\overline{|d|})}.
$$

Here $f(t,d)$ is the term frequency, $|d|$ is the passage length, and $\overline{|d|}$ is the mean passage length. The implementation uses the defaults of `rank_bm25.BM25Okapi` and passes positive-scoring candidates to fusion.

### Reciprocal Rank Fusion (RRF)

For one-based rank $r_L(d)$ of passage $d$ in list $L$, the implementation uses

$$
s_{\mathrm{RRF}}(d)=
\sum_{L:\,d\in L}\frac{1}{60+r_L(d)}.
$$

A passage ranked second by vector retrieval and fourth by BM25 receives $1/62+1/64\approx0.03175$. A passage missing from one list receives no contribution from that list. Because fusion uses ranks, vector distances and BM25 scores do not have to share a numerical scale.

### Near-duplicate filtering and reranking

In fused order, a candidate is skipped if its word set has Jaccard similarity of at least $0.65$ with any passage already retained:

$$
J(A,B)=\frac{|A\cap B|}{|A\cup B|}.
$$

Jina Reranker then assigns a relevance score $s_\theta(q,d)$ to each surviving query–passage pair and returns its top results. Fusion brings together candidates from two ranking methods. The reranker evaluates their relevance to the full query.

## Language handling

The active agent uses `openai/gpt-oss-120b` on Groq to produce the French tool query and generate the response. The configuration also declares `openai/gpt-oss-20b` as a translation model. This snapshot has no separate call to that model, so the 20B configuration is not counted as an executed translation stage.

## Dependencies and runtime inputs

The source imports `chromadb`, `groq`, `python-dotenv`, `rank-bm25`, and `requests`. The agent expects Jina and Groq credentials in a local environment and a prebuilt ChromaDB index. The corpus, derived passages, indexes, credentials, and virtual environment are excluded from version control.

The source snapshot retains a syntax error in the embedding module and does not include an index-building entry point. End-to-end execution has not been verified for this snapshot.
