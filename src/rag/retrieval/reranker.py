"""src/rag/retrieval/reranker.py

Reranking après la recherche vectorielle : ChromaDB retourne rapidement des
candidats "probablement pertinents" par similarité de vecteurs (bi-encoder,
rapide mais approximatif). Le reranker relit chaque paire (question, extrait)
ENSEMBLE (cross-encoder, plus lent mais plus précis) et retrie les résultats
par pertinence réelle.

Modèle : BAAI/bge-reranker-v2-m3 — version multilingue officiellement
recommandée par BAAI (contrairement à bge-reranker-base, pensé pour du
chinois/anglais et l'économie de ressources). Cohérent avec bge-m3 déjà
utilisé pour les embeddings.

Utilise CrossEncoder de sentence-transformers (déjà installé, pas de
nouvelle dépendance nécessaire).
"""

from sentence_transformers import CrossEncoder

from rag.config.settings import RERANKER_MODEL_NAME

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        print(f"Chargement du reranker : {RERANKER_MODEL_NAME}")
        _reranker = CrossEncoder(RERANKER_MODEL_NAME, max_length=512)
    return _reranker


def rerank(question, hits, top_k=None):
    """Retrie une liste de hits (dicts avec au moins une clé 'text') selon
    leur pertinence réelle vis-à-vis de la question. Retourne les top_k
    meilleurs (ou tous si top_k est None)."""
    if not hits:
        return hits

    reranker = get_reranker()
    sentence_pairs = [[question, hit["text"]] for hit in hits]
    scores = reranker.predict(sentence_pairs)

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = float(score)

    reranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
    return reranked[:top_k] if top_k else reranked
