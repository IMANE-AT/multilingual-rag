# Multilingual Document RAG

A Python retrieval-augmented generation pipeline for answering questions about a document collection. It prepares a JSON corpus, indexes multilingual BGE-M3 embeddings in ChromaDB, and reranks retrieved passages with a multilingual BGE cross-encoder. The generation step sends the strongest passages to a Groq-hosted model and returns a French answer alongside the retrieved sources.

## Installation

Use Python 3.11. Create and activate a virtual environment, then install the project from its root directory.

```bash
python -m venv .venv
python -m pip install -e .
```

Activate the environment with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell before running the install command.

## Try the example

The included corpus contains fictional library documents in English, French, and Spanish.

```bash
python build_rag.py --dry-run
```

This checks ingestion, cleaning, and chunking without downloading models or calling an API. The included corpus produces three passages.

To create the local ChromaDB index, run the same command without `--dry-run`. The embedding model downloads on first use. A full indexing run rebuilds this project's collection.

```bash
python build_rag.py
```

To generate an answer, set `GROQ_API_KEY` in your shell environment. The file `.env.example` shows the variable name. The CLI reads the key from the environment directly. The reranker downloads on the first question.

```bash
python -m rag.generation.generator "Combien de livres puis-je emprunter ?"
```

## Use another corpus

Pass `--corpus path/to/corpus.json` to the indexing command. Supply a UTF-8 JSON array with a unique string `id` and a `text` field per document. The `title`, `source`, and `category` fields are optional. Generated passages and the local vector index stay outside version control.

The retrieval path embeds the original question. A separate Groq-based French translation helper is available for callers who need to normalize queries before retrieval.
