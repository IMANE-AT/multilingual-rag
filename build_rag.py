"""build_rag.py — à la racine du projet

Orchestre : ingestion -> nettoyage -> chunking -> embeddings -> stockage.

Usage : python build_rag.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag.ingestion.loader import load_corpus
from rag.utils.cleaning import clean_text
from rag.utils.chunking import chunk_text
from rag.config.settings import MIN_TEXT_LENGTH, CHUNKS_DIR


def main():
    parser = argparse.ArgumentParser(description="Prepare or index a JSON document corpus.")
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "examples" / "corpus.json")
    parser.add_argument("--dry-run", action="store_true", help="Validate and chunk documents without loading models.")
    args = parser.parse_args()
    unified = load_corpus(args.corpus)

    print("\n--- 2. Nettoyage + chunking ---")
    seen_texts = set()
    documents, metadatas, ids = [], [], []
    skipped_short = skipped_duplicate = 0

    for entry in unified:
        text = clean_text(entry["text"])
        if len(text) < MIN_TEXT_LENGTH:
            skipped_short += 1
            continue

        dedup_key = text
        if dedup_key in seen_texts:
            skipped_duplicate += 1
            continue
        seen_texts.add(dedup_key)

        for j, chunk in enumerate(chunk_text(text)):
            documents.append(chunk)
            metadatas.append({
                "source": entry["source"],
                "type": entry["type"],
                **{k: str(v) for k, v in entry.get("metadata", {}).items() if v},
            })
            ids.append(f"{entry['id']}_chunk{j}")

    print(f"Ignorées (trop courtes) : {skipped_short}")
    print(f"Ignorées (doublons)     : {skipped_duplicate}")
    print(f"Chunks générés          : {len(documents)}")

    if not documents:
        parser.error("No usable passages were found in the corpus.")
    if args.dry_run:
        print(f"Dry run complete: {len(documents)} passages ready to index.")
        return

    from rag.embeddings.embedder import embed_texts
    from rag.vectordb.chroma_store import add_chunks

    embeddings = embed_texts(documents)
    add_chunks(documents, embeddings, metadatas, ids)

    with open(CHUNKS_DIR / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(documents, file, ensure_ascii=False, indent=2)
    print(f"Indexed {len(documents)} passages.")


if __name__ == "__main__":
    main()
