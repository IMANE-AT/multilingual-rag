from pathlib import Path
from dotenv import load_dotenv
import os



ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

load_dotenv(ROOT_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")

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

EMBEDDING_MODEL_NAME = "jina-embeddings-v4"
COLLECTION_NAME = "multilingual_rag"

TOP_K= 5
RERANK_CANDIDATES = 20
RERANKER_MODEL_NAME="jina-reranker-v3"
LLM_MODEL_NAME="openai/gpt-oss-120b"
TRANSLATION_MODEL_NAME = "openai/gpt-oss-20b"
LLM_MAX_TOKENS = 500
