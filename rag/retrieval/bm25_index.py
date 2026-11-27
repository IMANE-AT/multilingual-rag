"""
src/rag/retrieval/bm25_index.py

Recherche par mots-clés (BM25), en complément de la recherche vectorielle
sémantique. Utile pour les termes exacts que l'embedding peut mal capturer :
identifiants, noms propres, acronymes et références numériques.

Construit en mémoire à partir de ChromaDB au premier appel -- quelques
centaines de chunks, reconstruction en quelques millisecondes, pas besoin de
persister un index séparé sur disque qui pourrait se désynchroniser de la
collection réelle.

Prérequis : pip install rank_bm25
"""
import re

from rank_bm25 import BM25Okapi

from rag.vectordb.chroma_store import get_collection

_bm25 = None
_ids = None
_documents = None
_metadatas = None

_TOKEN_RE = re.compile(r"[a-zàâäéèêëïîôöùûüç0-9*#]+")


def _tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def _build_index():
    global _bm25, _ids, _documents, _metadatas
    collection = get_collection()
    result = collection.get(include=["documents", "metadatas"])
    _ids = result["ids"]
    _documents = result["documents"]
    _metadatas = result["metadatas"]
    _bm25 = BM25Okapi([_tokenize(doc) for doc in _documents])


def bm25_search(query, top_k=20):
    """Retourne les top_k chunks les plus pertinents au sens BM25 (mots-clés
    en commun), au même format que les hits du retrieval vectoriel (id, text,
    metadata), pour pouvoir être fusionnés avec eux ensuite."""
    if _bm25 is None:
        _build_index()

    scores = _bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    return [
        {"id": _ids[i], "text": _documents[i], "metadata": _metadatas[i], "bm25_score": float(scores[i])}
        for i in ranked
        if scores[i] > 0  # aucun mot en commun -> pas pertinent, on l'exclut
    ]


def reset_index():
    """À appeler après une réingestion (collection ChromaDB reconstruite)
    pendant que le service tourne, pour forcer la reconstruction de l'index
    BM25 au prochain appel plutôt que de servir un index périmé."""
    global _bm25
    _bm25 = None