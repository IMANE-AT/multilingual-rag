import re

from rag.embeddings.embedder import embed_texts
from rag.vectordb.chroma_store import query as chroma_query
from rag.retrieval.reranker import rerank
from rag.retrieval.bm25_index import bm25_search
_WORD_RE = re.compile(r"[a-zàâäéèêëïîôöùûüç0-9]+")


def _is_near_duplicate(text_a, text_b, threshold=0.65):
    words_a = set(_WORD_RE.findall(text_a.lower()))
    words_b = set(_WORD_RE.findall(text_b.lower()))
    if not words_a or not words_b:
        return False
    overlap = len(words_a & words_b) / len(words_a | words_b)
    return overlap >= threshold


 
def _reciprocal_rank_fusion(*ranked_lists, k=60):
    """Combine plusieurs listes déjà triées par pertinence en une seule liste
    fusionnée : chaque document reçoit un score de 1/(k + rang) par liste où
    il apparaît, sommés sur toutes les listes. RRF ne compare jamais les
    scores bruts des deux méthodes entre eux (une distance vectorielle et un
    score BM25 ne sont pas sur la même échelle) -- seul le RANG dans chaque
    liste compte, ce qui évite qu'une méthode domine artificiellement
    l'autre.
    """
    scores = {}
    items = {}
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            doc_id = item["id"]
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
            items[doc_id] = item
    return sorted(items.values(), key=lambda item: scores[item["id"]], reverse=True)



def retrieve(query, n_results=5, overfetch_factor=4, use_reranker=True):
    """Retourne les chunks les plus pertinents pour une question donnée.
 
    Pipeline hybride :
    1. Recherche vectorielle (sémantique) ET recherche BM25 (mots-clés
       exacts -- identifiants, noms propres, acronymes) en parallèle logique,
       sur-échantillonnées.
    2. Fusion par Reciprocal Rank Fusion des deux classements.
    3. Filtre anti-quasi-doublon.
    4. Reranking (cross-encoder) -- réordonne les survivants et ne garde
       que les n_results vraiment les plus pertinents.
    """
    query_embedding = embed_texts([query], input_type="retrieval.query", show_progress=False)[0]
    results = chroma_query(query_embedding, n_results=n_results * overfetch_factor)
 
    vector_hits = [
        {"id": id_, "text": doc, "metadata": meta, "distance": dist}
        for id_, doc, meta, dist in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]
    keyword_hits = bm25_search(query, top_k=n_results * overfetch_factor)
 
    fused = _reciprocal_rank_fusion(vector_hits, keyword_hits)
 
    hits = []
    for item in fused:
        if any(_is_near_duplicate(item["text"], h["text"]) for h in hits):
            continue
        hits.append(item)
 
    if use_reranker and hits:
        return rerank(query, hits, top_n=n_results)
 
    return hits[:n_results]




    

