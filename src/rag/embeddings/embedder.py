from sentence_transformers import SentenceTransformer
from rag.config.settings import EMBEDDING_MODEL_NAME

_model = None


def get_model():
    global _model
    if _model is None:
        print(f"Chargement du modèle d'embedding : {EMBEDDING_MODEL_NAME}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts, batch_size=32, show_progress=True):
    model = get_model()
    return model.encode(texts, batch_size=batch_size, show_progress_bar=show_progress)
