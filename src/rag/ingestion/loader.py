"""Load a UTF-8 JSON corpus and normalize records for indexing."""

import json

from rag.config.settings import CLEANED_DIR, ROOT_DIR


def load_corpus(path):
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError("The corpus must be a JSON array of documents.")

    documents = []
    seen_ids = set()
    for record in records:
        document_id = record["id"]
        if not isinstance(document_id, str) or not document_id.strip() or document_id in seen_ids:
            raise ValueError("Each document must have a unique, nonempty string ID.")
        seen_ids.add(document_id)
        text = "\n".join(part.strip() for part in (record.get("title", ""), record["text"]) if part.strip())
        documents.append({
            "id": document_id,
            "source": record.get("source", path.name),
            "type": "document",
            "text": text,
            "metadata": {"category": record.get("category", "")},
        })
    return documents


if __name__ == "__main__":
    corpus = load_corpus(ROOT_DIR / "data" / "examples" / "corpus.json")
    (CLEANED_DIR / "unified_corpus.json").write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8"
    )
