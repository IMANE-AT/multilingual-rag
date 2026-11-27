import requests

from rag.config.settings import (
    JINA_API_KEY,
    RERANKER_MODEL_NAME,
)

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
MODEL = RERANKER_MODEL_NAME

_API_KEY = JINA_API_KEY


def rerank(question, hits, top_n=5):
    if not _API_KEY:
        raise RuntimeError(
            "JINA_API_KEY n'est pas définie. "
            "Ajoute-la à ton environnement avant de lancer le pipeline."
        )
    if not hits:
        return hits

    headers = {
        "Authorization": f"Bearer {_API_KEY}",
        "Content-Type": "application/json",
    }
    documents = [h["text"] for h in hits]

    response = requests.post(
        JINA_RERANK_URL,
        headers=headers,
        json={"model": MODEL, "query": question, "documents": documents, "top_n": top_n},
        timeout=30,
    )
    response.raise_for_status()
    results = response.json()["results"]

    return [
        {**hits[r["index"]], "rerank_score": r["relevance_score"]}
        for r in results
    ]