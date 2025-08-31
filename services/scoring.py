from __future__ import annotations
"""
Scoring du matching CV ↔ Offre.

Trois métriques :
- TF-IDF (cosinus) : similarité de vocabulaire.
- Couverture mots-clés : part des “mots forts” du JD retrouvés dans le CV.
- Sémantique (embeddings OpenAI) : similarité de sens.

Retourne des valeurs dans [0..1], plus un score global pondéré.
"""

from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from text_utils import normalize_text, detect_language, top_keywords, get_stopwords

# Embeddings OpenAI (facultatif si OPENAI_API_KEY absent)
import os
from openai import OpenAI


def _embed(text: str) -> List[float]:
    """Retourne un embedding OpenAI (ou [] si indisponible/erreur)."""
    key = os.getenv("OPENAI_API_KEY")
    if not key or not text.strip():
        return []
    try:
        cli = OpenAI()
        resp = cli.embeddings.create(model="text-embedding-3-small", input=text[:8000])
        return resp.data[0].embedding
    except Exception:
        return []


def _cos(a: List[float], b: List[float]) -> float:
    """Cosinus entre deux vecteurs Python (liste floats)."""
    if not a or not b:
        return 0.0
    import numpy as np
    va = np.array(a).reshape(1, -1)
    vb = np.array(b).reshape(1, -1)
    sim = float(va @ vb.T / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))
    # Normalisation de sécurité vers [0..1]
    return max(0.0, min(1.0, (sim + 1) / 2))


def tfidf_similarity(a: str, b: str) -> float:
    """Cosinus TF-IDF sur les deux textes normalisés."""
    texts = [normalize_text(a), normalize_text(b)]
    vec = TfidfVectorizer(stop_words=list(get_stopwords("en") | get_stopwords("fr")))
    try:
        mat = vec.fit_transform(texts)
        sim = cosine_similarity(mat[0:1], mat[1:2])[0][0]
        return float(max(0.0, min(1.0, sim)))
    except ValueError:
        return 0.0


def keyword_coverage(cv_text: str, jd_text: str, lang: str) -> (float, List[str], List[str]):
    """Retourne (score_couverture, liste_couverts, liste_manquants)."""
    jd_keys = top_keywords(jd_text, lang=lang, k=40)
    cv_keys = set(top_keywords(cv_text, lang=lang, k=200))
    if not jd_keys:
        return 0.0, [], []
    covered = [w for w in jd_keys if w in cv_keys]
    missing = [w for w in jd_keys if w not in cv_keys]
    score = len(covered) / max(1, len(jd_keys))
    return float(score), covered, missing


def compute_ats_scores(cv_text: str, jd_text: str, weights: Dict[str, float] | None = None) -> Dict:
    """
    Calcule les trois métriques + le score global.
    weights : {"similarity": w1, "coverage": w2, "semantic": w3}
    """
    lang_cv = detect_language(cv_text)
    lang_jd = detect_language(jd_text)
    lang = lang_cv if lang_cv == lang_jd else "en"

    sim_tfidf = tfidf_similarity(cv_text, jd_text)
    cov, covered, missing = keyword_coverage(cv_text, jd_text, lang)

    emb_cv = _embed(cv_text)
    emb_jd = _embed(jd_text)
    sim_sem = _cos(emb_cv, emb_jd)

    W = {"similarity": 0.4, "coverage": 0.4, "semantic": 0.2}
    if weights:
        W.update(weights)

    base = (W["similarity"] * sim_tfidf) + (W["coverage"] * cov) + (W["semantic"] * sim_sem)

    return {
        "language": lang,
        "similarity": round(sim_tfidf, 3),
        "coverage": round(cov, 3),
        "semantic": round(sim_sem, 3),
        "base_score": round(base, 3),
        "covered": covered,
        "missing": missing,
        "explain": {
            "tfidf": "Cosinus sur vecteurs TF-IDF (vocabulaire partagé).",
            "semantic": "Cosinus sur embeddings OpenAI (proximité de sens même sans mots identiques).",
            "coverage": "Part des mots-clés forts de l’offre présents dans le CV.",
            "global": "Moyenne pondérée des trois métriques.",
        },
        "weights": W,
    }
