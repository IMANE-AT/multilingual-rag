
from rag.generation.Llm import call_llm
from rag.config.settings import TRANSLATION_MODEL_NAME

_TRANSLATION_PROMPT = """Traduis la question suivante en français standard, \
en gardant exactement le même sens et la même intention. Réponds UNIQUEMENT \
avec la traduction, sans préambule ni explication. Si la question est déjà \
en français, renvoie-la telle quelle.

Question : {question}"""


def translate_to_french(question):
    prompt = _TRANSLATION_PROMPT.format(question=question)
    translated = call_llm(
        system_prompt="Tu es un traducteur précis. Tu réponds uniquement avec la traduction demandée, rien d'autre.",
        user_message=prompt,
        max_tokens=60,  # une question traduite reste courte
        model=TRANSLATION_MODEL_NAME,
    )
    return translated.strip()
