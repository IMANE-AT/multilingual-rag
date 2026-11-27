"""
src/rag/utils/chunking.py

Découpage récursif: essaie d'abord de couper aux paragraphes, puis aux
phrases, puis aux mots — ne coupe JAMAIS en plein milieu d'un mot.

Historique :
- v1 (découpage brut par caractères) : coupait en plein mot, aucune métadonnée.
- v2 (découpage récursif hiérarchique) : bien meilleur, mais _merge_splits
  avait un bug qui laissait passer des chunks jusqu'à ~2x CHUNK_SIZE quand
  un gros élément restait seul dans le buffer d'overlap. Corrigé ci-dessous.
- v3 (cette version) : v2 + fix overflow + fusion des micro-fragments
  résiduels + métadonnées de traçabilité + dédup des documents identiques.
"""
from rag.config.settings import CHUNK_SIZE, CHUNK_OVERLAP

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""]

# En dessous de cette taille, un chunk est fusionné avec son voisin plutôt
# que gardé isolé (évite les fragments type "En savoir plus" ou "code puk").
# Peut légèrement faire dépasser CHUNK_SIZE le chunk fusionné : compromis
# assumé, un chunk un peu plus long vaut mieux qu'un fragment sans contexte.
MIN_CHUNK_SIZE = max(50, CHUNK_SIZE // 8)


def _merge_splits(splits, separator, chunk_size, chunk_overlap):
    """Recolle des petits morceaux ensemble jusqu'à approcher chunk_size,
    en gardant un chevauchement de quelques unités entre chunks consécutifs."""
    chunks = []
    current_chunk = []
    current_len = 0
    for s in splits:
        s_len = len(s) + len(separator)
        if current_len + s_len > chunk_size and current_chunk:
            chunks.append(separator.join(current_chunk).strip())
            # Trim tant qu'on est au-dessus de l'overlap voulu OU que ce
            # qu'il reste + le nouvel élément dépasserait encore chunk_size.
            # (le seul test `len(current_chunk) > 1` ne suffit pas : un
            # gros dernier élément peut rester "trop plein" et faire
            # déborder silencieusement le chunk suivant de plusieurs
            # centaines de caractères)
            while current_chunk and (
                current_len > chunk_overlap or current_len + s_len > chunk_size
            ):
                removed = current_chunk.pop(0)
                current_len -= len(removed) + len(separator)
        current_chunk.append(s)
        current_len += s_len
    if current_chunk:
        chunks.append(separator.join(current_chunk).strip())
    return [c for c in chunks if c]


def recursive_character_split(text, chunk_size=None, chunk_overlap=None, separators=None):
    """Découpe le texte en respectant une hiérarchie de séparateurs :
    paragraphes -> lignes -> phrases -> mots -> caractères (dernier recours).
    Ne casse un mot que si un seul "mot" dépasse à lui seul chunk_size."""
    chunk_size = chunk_size or CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else CHUNK_OVERLAP
    separators = separators or DEFAULT_SEPARATORS
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []
    separator = separators[0]
    remaining_separators = separators[1:]
    splits = text.split(separator) if separator else list(text)
    good_splits = []
    chunks = []
    for s in splits:
        if len(s) < chunk_size:
            good_splits.append(s)
        else:
            if good_splits:
                chunks.extend(_merge_splits(good_splits, separator, chunk_size, chunk_overlap))
                good_splits = []
            if remaining_separators:
                chunks.extend(recursive_character_split(s, chunk_size, chunk_overlap, remaining_separators))
            else:
                chunks.append(s)
    if good_splits:
        chunks.extend(_merge_splits(good_splits, separator, chunk_size, chunk_overlap))
    return chunks


def merge_tiny_chunks(chunks, min_size=MIN_CHUNK_SIZE, separator=" "):
    """Fusionne les chunks trop petits (titres isolés, libellés de lien type
    'En savoir plus') avec le chunk suivant, pour qu'aucun fragment sans
    valeur sémantique ne se retrouve seul dans l'index."""
    if not chunks:
        return chunks
    merged = []
    buffer = ""
    for c in chunks:
        buffer = (buffer + separator + c).strip() if buffer else c
        if len(buffer) >= min_size:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = (merged[-1] + separator + buffer).strip()
        else:
            merged.append(buffer)
    return merged


def chunk_text(text, chunk_size=None, overlap=None):
    """Point d'entrée utilisé par le reste du pipeline (même signature qu'avant)."""
    raw = recursive_character_split(text, chunk_size, overlap)
    return merge_tiny_chunks(raw)


def chunk_document(doc, chunk_size=None, overlap=None):
    """Découpe un document du corpus unifié (dict avec id/source/type/text/
    metadata) et retourne une liste de chunks enrichis, traçables jusqu'à la
    source (contrairement à une simple liste de strings)."""
    texts = chunk_text(doc["text"], chunk_size, overlap)
    metadata = doc.get("metadata", {}) or {}
    return [
        {
            "chunk_id": f"{doc['id']}_chunk{i}",
            "doc_id": doc["id"],
            "source": doc.get("source"),
            "type": doc.get("type"),
            "url": metadata.get("url", ""),
            "categorie": metadata.get("categorie", ""),
            "chunk_index": i,
            "n_chunks": len(texts),
            "text": t,
        }
        for i, t in enumerate(texts)
    ]


def chunk_corpus(corpus, chunk_size=None, overlap=None):
    """Applique chunk_document sur tout le corpus et déduplique les documents
    strictement identiques (même texte) avant de chunker, pour éviter
    d'indexer deux fois un contenu scrapé en double (ex: fiches Recharges)."""
    seen_texts = set()
    all_chunks = []
    for doc in corpus:
        key = doc["text"].strip()
        if key in seen_texts:
            continue
        seen_texts.add(key)
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks
