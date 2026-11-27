import modulemport requests

from rag.config.settings import (
    JINA_API_KEY,
    EMBEDDING_MODEL_NAME,
)

JINA_API_URL = "https://api.jina.ai/v1/embeddings"
MODEL = EMBEDDING_MODEL_NAME

BATCH_SIZE = 100

_API_KEY = JINA_API_KEY


def embed_texts(texts, input_type="retrieval.passage", show_progress=False):
    
    if not _API_KEY:
        raise RuntimeError(
            "JINA_API_KEY n'est pas définie. "
            "Ajoute-la à ton environnement avant de lancer le pipeline."
        )
    if not texts:
        return []

    headers = {
        "Authorization": f"Bearer {_API_KEY}",
        "Content-Type": "application/json",
    }

    all_embeddings = []
    batches = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]

    for i, batch in enumerate(batches):
        if show_progress:
            print(f"Embedding batch {i + 1}/{len(batches)} ({len(batch)} textes)...")

        response = requests.post(
            JINA_API_URL,
            headers=headers,
            json={"model": MODEL, "task": input_type, "input": batch},
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()

        
        results = sorted(data["data"], key=lambda r: r["index"])
        all_embeddings.extend(r["embedding"] for r in results)

    return all_embeddings


