import json

from groq import Groq

from rag.config.settings import GROQ_API_KEY, LLM_MODEL_NAME

from rag.retrieval.retriever import retrieve

client = Groq(api_key=GROQ_API_KEY)

MODEL = LLM_MODEL_NAME
MAX_TOOL_CALLS = 3  # limite pour éviter une boucle de recherche trop longue
 
RAG_TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": (
            "Recherche dans le corpus de documents. "
            "Les données sont en français : reformule toujours ta requête en français, "
            "La requête envoyée à l'outil doit toujours être en français, "
            "même si l'utilisateur parle en arabe, en darija ou dans une autre langue. "
            "Ne traduis pas simplement mot à mot : reformule la demande sous forme " 
            "d'une requête claire, précise et orientée vers les informations " 
            "à rechercher dans la base. "
            "À utiliser pour toute question factuelle couverte par le corpus. "
            "Utilise obligatoirement cet outil lorsqu'une réponse nécessite des " 
            "informations factuelles du corpus. "
            "Ne réponds pas à partir de tes connaissances internes lorsqu'une " 
            "information peut être obtenue depuis cette base."
            "Avant d'appeler cet outil, analyse l'intention de l'utilisateur "
            "et construis une requête de recherche optimisée pour récupérer les " 
            "informations nécessaires à la réponse. "
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Requête de recherche en français, reformulée à partir de " 
                    "l'intention de l'utilisateur. Elle doit être claire, précise " 
                    "et suffisamment spécifique pour retrouver les informations " 
                    "pertinentes dans la base de connaissances.",
                }
            },
            "required": ["query"],
        },
    },
}  

SYSTEM_PROMPT = """Tu es un assistant de recherche documentaire multilingue.
Ton objectif est d'aider l'utilisateur tout en restant fiable.

Pour toute question factuelle couverte par le corpus, tu dois
appeler search_knowledge_base avant de répondre -- ne réponds jamais
de mémoire sur ces sujets, même si tu penses connaître la réponse.
Tu peux appeler l'outil plusieurs fois si la première recherche est
insuffisante ou si la question comporte plusieurs parties distinctes.

Règles strictes :
- Si les documents décrivent une procédure, présente les étapes dans l’ordre.
- Mentionne les alternatives documentées quand elles sont pertinentes.
- Si les résultats de recherche ne contiennent pas la réponse, dis
  clairement que tu ne sais pas plutôt que d’inventer.

-Lorsque le contexte contient des informations précises (prix, montants, dates, numéros, quotas, durées, liens, conditions, etc.), intègre-les naturellement dans la réponse.
-Ne supprime pas ces informations importantes et ne les remplace pas par des formulations vagues.
- Réponds dans la même langue que la question originale de l'utilisateur,
  même si tu as cherché en français en interne.
- Style naturel, concis, professionnel. Ne mentionne jamais "l'outil",
  "la base de données" ou "le contexte" à l'utilisateur.
- Pour une salutation ou une question hors du périmètre documentaire,
  réponds directement sans chercher.
"""


def answer(question, verbose=False):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_calls_used = 0

    while True:
        force_final = tool_calls_used >= MAX_TOOL_CALLS
        api_params = {
            "model": MODEL,
            "max_tokens": 600,
            "messages": messages,
        }

        if not force_final:
            api_params["tools"] = [RAG_TOOL]

        response = client.chat.completions.create(**api_params)
        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            return message.content

        for tool_call in message.tool_calls:
            tool_calls_used += 1
            args = json.loads(tool_call.function.arguments)
            query = args["query"]
            if verbose:
                print(f"  [recherche #{tool_calls_used}] {query!r}")

            hits = retrieve(query, n_results=5)
            context = "\n\n".join(
                f"[{h['metadata'].get('categorie', '')}] {h['text']}" for h in hits
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": context or "Aucun résultat trouvé pour cette recherche.",
            })


#if __name__ == "__main__":
    for q in [
        "Quels documents sont disponibles sur la bibliothèque ?",
        "Kifach nsta3er ktab ?",
        "Quels livres sont disponibles sur la Lune ?",
    ]:
        print(f"QUESTION : {q}")
        print(f"RÉPONSE  : {answer(q, verbose=True)}")
        print("-" * 60)
  