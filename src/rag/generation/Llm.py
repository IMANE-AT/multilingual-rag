"""src/rag/generation/llm.py

Appel technique au LLM, isolé du reste : generator.py ne sait pas quel
fournisseur est utilisé, juste qu'il peut appeler call_llm(system, message).
Si un jour tu changes de fournisseur, seul ce fichier a besoin d'être modifié.

Fournisseur actuel : Groq (gratuit, très rapide — important pour un assistant
vocal où la latence compte). Modèle Llama 3.3 70B, bonne qualité pour du RAG
(répondre à partir d'un contexte déjà fourni, pas de raisonnement complexe).

Prérequis : variable d'environnement GROQ_API_KEY définie, et
    pip install groq
"""

from __future__ import annotations

from typing import Optional

from groq import Groq

from rag.config.settings import LLM_MODEL_NAME, LLM_MAX_TOKENS

_client = None


def get_client():
    global _client
    if _client is None:
        _client = Groq()
    return _client


def call_llm(system_prompt, user_message, max_tokens=None, model=None):
    client = get_client()
    response = client.chat.completions.create(
        model=model or LLM_MODEL_NAME,
        max_tokens=max_tokens or LLM_MAX_TOKENS,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


# Compatibility alias for imports that use lowercase module name on case-sensitive systems.
try:
    import importlib
    import sys

    llm_module = importlib.import_module("rag.generation.Llm")
    sys.modules.setdefault("rag.generation.llm", llm_module)
except Exception:
    pass
