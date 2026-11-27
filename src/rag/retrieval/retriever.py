from rag.embeddings.embedder import embed_texts
from rag.vectordb.chroma_store import query as chroma_query
from rag.retrieval.reranker import rerank
from rag.config.settings import TOP_K, RERANK_CANDIDATES


def retrieve(question, n_results=TOP_K, use_reranker=True):
    """Return the most relevant indexed passages for a query."""
    n_candidates = RERANK_CANDIDATES if use_reranker else n_results
    query_embedding = embed_texts([question], show_progress=False)[0]
    results = chroma_query(query_embedding, n_results=n_candidates)

    hits= []
    if results["documents"] and results["documents"][0]:
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append({"text": doc, "metadata": meta, "distance": dist})

    # Si aucun résultat, on s'arrête ici
    if not hits:
        return []

    if use_reranker:
        hits = rerank(question, hits, top_k=n_results)

    return hits
