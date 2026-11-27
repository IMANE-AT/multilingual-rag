"""src/rag/vectordb/chroma_store.py"""

import chromadb
from rag.config.settings import CHROMA_DIR, COLLECTION_NAME

_client = None


def get_collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client.get_or_create_collection(name=COLLECTION_NAME)


def reset_collection():
    """Supprime et recrée la collection : à appeler avant une reconstruction
    complète du pipeline (python build_rag.py), sinon get_or_create_collection
    réutilise la collection existante sur disque et les nouveaux chunks
    s'ajoutent aux anciens au lieu de les remplacer. Pire : si un id est déjà
    présent, ChromaDB garde silencieusement l'ancienne version et ignore la
    nouvelle (pas d'erreur, pas d'avertissement) — donc sans ce reset, une
    correction de chunking.py peut ne jamais se répercuter dans la base."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        _client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass  # la collection n'existait pas encore, rien à supprimer
    return _client.get_or_create_collection(name=COLLECTION_NAME)


def add_chunks(documents, embeddings, metadatas, ids, batch_size=500, reset=True):
    collection = reset_collection() if reset else get_collection()
    for i in range(0, len(documents), batch_size):
        collection.add(
            documents=documents[i:i+batch_size],
            embeddings=[e.tolist() if hasattr(e, "tolist") else e for e in embeddings[i:i+batch_size]],
            metadatas=metadatas[i:i+batch_size],
            ids=ids[i:i+batch_size],
        )


def query(query_embedding, n_results=5):
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return {"documents": [], "metadatas": [], "distances": []}
    return collection.query(
        query_embeddings=[query_embedding.tolist() if hasattr(query_embedding, "tolist") else query_embedding],
        n_results=min(n_results, count),
    )
