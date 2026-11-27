"""src/rag/generation/prompt_builder.py

Logique d'assemblage du prompt final : combine les chunks récupérés et la
question de l'utilisateur en un message prêt à envoyer au LLM. Ne contient
aucun texte de prompt en dur (ça, c'est dans prompts.py) — uniquement la
mécanique de mise en forme, indépendante du prompt système utilisé.
"""


def build_context(hits):
    """Assemble les chunks récupérés en un contexte numéroté, pour que le
    prompt soit vérifiable après coup (quel extrait a servi à quelle
    affirmation, utile pour détecter une éventuelle hallucination)."""
    parts = []
    for i, hit in enumerate(hits, 1):
        source = hit["metadata"].get("category") or hit["metadata"].get("source", "")
        parts.append(f"[Extrait {i} — {source}]\n{hit['text']}")
    return "\n\n".join(parts)


def build_user_message(question, hits):
    context = build_context(hits)
    return f"Passages du corpus :\n\n{context}\n\nQuestion : {question}"
