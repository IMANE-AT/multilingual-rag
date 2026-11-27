"""src/rag/generation/generator.py

Étape 2 du pipeline (génération) : orchestre retrieve() -> prompts.py +
prompt_builder.py -> llm.py pour produire une vraie réponse rédigée à partir
du contexte trouvé, au lieu de montrer des extraits bruts à l'utilisateur.

Usage : python -m rag.generation.generator
"""

import argparse

from rag.retrieval.retriever import retrieve
from rag.generation.Prompts import SYSTEM_PROMPT_SUPPORT_CLIENT
from rag.generation.prompt_builder import build_user_message
from rag.generation.Llm import call_llm
from rag.config.settings import TOP_K


def generate_answer(question, n_results=None):
    hits = retrieve(question, n_results=n_results or TOP_K)

    if not hits:
        return {
            "answer": "Je n'ai pas trouvé d'information sur ce sujet dans ma base de connaissances.",
            "sources": [],
        }

    user_message = build_user_message(question, hits)
    answer = call_llm(SYSTEM_PROMPT_SUPPORT_CLIENT, user_message)

    return {"answer": answer, "sources": hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Answer a question using the indexed corpus.")
    parser.add_argument("question")
    args = parser.parse_args()
    result = generate_answer(args.question)
    print(result["answer"])
    for hit in result["sources"]:
        print(f"- [{hit['metadata'].get('source', '')}] {hit['text'][:120]}")
