import re
from collections import Counter

_SENTENCE_END = (".", "!", "?", ":")


def clean_text(text):
    text = text.replace("\xa0", " ")  # espaces insécables issues du scraping HTML
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\.{2,}", ".", text)
    return text.strip()


def _normalize(frag):
    """Forme normalisée d'un fragment, utilisée uniquement pour la comparaison
    (dédoublonnage), jamais pour l'affichage."""
    return re.sub(r"\s+", " ", frag.lower()).strip(" .,;:-")


def clean_and_join_details(details, title=None):
    """Rejoint des fragments de texte (scraping HTML nœud par nœud), en
    filtrant : fragments trop courts, ponctuation isolée, doublons exacts
    ET quasi-doublons (ex: un titre répété puis ré-englobé dans la phrase
    suivante, cas fréquent quand le scraper capture un nœud parent et son
    enfant).

    `title` (optionnel) : si fourni, il est ajouté à l'ensemble des formes
    déjà "vues" avant même de parcourir `details`. Ça évite le bug fréquent
    où details[0] == title (le scraper capture le titre comme premier
    élément de la liste) : sans ça, le titre finit dupliqué deux fois dans
    le texte final, une fois via clean_and_join_details, une fois via le
    `f"{title}\\n{full_text}"` fait par l'appelant."""
    seen_norms = []
    cleaned = []

    if title:
        norm_title = _normalize(title)
        if norm_title:
            seen_norms.append(norm_title)

    for frag in details:
        frag = frag.strip()
        if len(frag) < 3 or frag in {".", "..", "...", "-"}:
            continue

        norm = _normalize(frag)
        if not norm:
            continue

        # Doublon exact ou quasi-doublon : le fragment est inclus dans un
        # fragment déjà gardé, ou l'inverse (ex: "Recharge Réseaux Sociaux"
        # suivi de "Recharge Réseaux Sociaux : Restez connectés...")
        if any(norm == prev or norm in prev or prev in norm for prev in seen_norms):
            continue

        seen_norms.append(norm)

        # Ponctue la fin du fragment précédent avant d'enchaîner, pour éviter
        # les phrases collées type "...réseaux sociaux Comment recharger ?"
        if cleaned and not cleaned[-1].endswith(_SENTENCE_END):
            cleaned[-1] += "."

        cleaned.append(frag)

    return " ".join(cleaned)


def is_flattened_table(text):
    """Détecte (heuristique, volontairement conservatrice) un tableau PDF à
    plusieurs colonnes extrait en texte plat, où le même libellé revient
    3 fois ou plus coup sur coup avec juste une valeur qui change
    (ex: '1 mois 1 mois 1 mois', 'Durée d'engagement : 12 mois Durée
    d'engagement : 12 mois Durée d'engagement : 12 mois' — signature d'un
    tableau à 3 colonnes aplati en une ligne).

    Ce n'est PAS un doublon au sens classique (les valeurs diffèrent par
    colonne) donc ce n'est pas réparable par dédoublonnage de fragments :
    ça sert seulement à FLAGUER ces entrées pour revue/ré-extraction
    manuelle (ex: pdfplumber/camelot en mode 'table'), jamais à les
    supprimer silencieusement (on perdrait une info par colonne).

    Volontairement strict (3+ répétitions consécutives, pas juste 2) pour
    éviter les faux positifs sur des tournures françaises normales qui se
    répètent une seule fois dans une page (fréquent, pas un signal fiable)."""
    # Idée : une énumération légitime ("5 Dh | 10 Dh | 20 Dh | 30 Dh") répète
    # une UNITÉ nue sans texte autour ; un tableau aplati répète un vrai
    # LIBELLÉ (2+ mots) avec juste le nombre qui change ("Durée
    # d'engagement : 12 mois ... Durée d'engagement : 12 mois ..."). On
    # neutralise donc les nombres (# ) puis on cherche un groupe de mots
    # (≥2 mots alphabétiques, pas juste l'unité) qui se répète 3x ou plus —
    # ça élimine les simples listes de prix, qui n'ont pas de libellé
    # textuel répété autour de chaque valeur.
    normalized = re.sub(r"\d[\d.,]*", "#", text.lower())
    words = re.findall(r"[a-zàâäéèêëïîôöùûüç#]+", normalized)
    n = 4
    seen = {}
    for i in range(len(words) - n + 1):
        gram_words = words[i:i + n]
        if gram_words.count("#") == 0 or sum(len(w) > 2 and w != "#" for w in gram_words) < 2:
            continue
        gram = " ".join(gram_words)
        seen.setdefault(gram, []).append(i)
    for gram, positions in seen.items():
        if len(positions) >= 3:
            return True
    return False
