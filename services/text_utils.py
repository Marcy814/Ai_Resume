from __future__ import annotations
"""
Fonctions utilitaires NLP minimales : détection de langue, normalisation, tokenisation,
stopwords FR/EN et extraction de mots-clés fréquents (sans lib lourde).
"""

import re
from langdetect import detect
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Stopwords FR simples ; ajuster si nécessaire.
FRENCH_STOPWORDS = set(
    """
    au aux avec ce ces dans de des du elle en et eux il je la le leur lui ma mais me même
    mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous
    c d j l m n s t y est êtes suis es sont ai as avons avez ont était étaient étais être faut peut plus moins très aussi
    afin alors ainsi comme donc lorsque puisque tandis tandisque tout toute tous toutes encore déjà car où quand quoi quel quelle quels quelles
    parce pourquoi rien personne jamais toujours souvent parfois
    """.split()
)

COMMON_PUNCT = r"[\n\r\t\.,;:!\?\(\)\[\]\{\}\-_/\\'\"\|]"


def detect_language(text: str) -> str:
    """Retourne 'fr' ou 'en' (par défaut 'en' en cas d’échec)."""
    try:
        lang = detect(text)
        return "fr" if lang.startswith("fr") else "en"
    except Exception:
        return "en"


def normalize_text(text: str) -> str:
    """Passe en minuscule, supprime la ponctuation et compresse les espaces."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(COMMON_PUNCT, " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Retourne une liste de tokens (séparateur espace) après normalisation."""
    return [t for t in normalize_text(text).split(" ") if t]


def get_stopwords(lang: str) -> set[str]:
    """Retourne l’ensemble de stopwords fonction de la langue détectée."""
    base_en = set(ENGLISH_STOP_WORDS)
    if lang == "fr":
        return FRENCH_STOPWORDS | {"les", "des", "plus", "moins", "ainsi"}
    # Par défaut, mélange pour textes bilingues
    return base_en | FRENCH_STOPWORDS


def top_keywords(text: str, lang: str = "en", k: int = 25) -> list[str]:
    """
    Récupère les k mots les plus fréquents (sans stopwords, longueur > 2).
    Utile pour une première estimation de “mots forts” côté offre.
    """
    tokens = [t for t in tokenize(text) if t not in get_stopwords(lang) and len(t) > 2]
    freq: dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:k]]
