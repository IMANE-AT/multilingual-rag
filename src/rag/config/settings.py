from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

RAW_DIR = ROOT_DIR / "data" / "raw"
CLEANED_DIR = ROOT_DIR / "data" / "cleaned"
CHUNKS_DIR = ROOT_DIR / "data" / "chunks"
EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings"
CHROMA_DIR = ROOT_DIR / "data" / "embeddings" / "chroma_db"

for d in [RAW_DIR, CLEANED_DIR, CHUNKS_DIR, EMBEDDINGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
MIN_TEXT_LENGTH = 20

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "multilingual_rag"

TOP_K= 5
RERANK_CANDIDATES = 20
RERANKER_MODEL_NAME="BAAI/bge-reranker-v2-m3"
LLM_MODEL_NAME="llama-3.3-70b-versatile"
TRANSLATION_MODEL_NAME = "llama-3.1-8b-instant"
LLM_MAX_TOKENS = 500
