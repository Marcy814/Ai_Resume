from __future__ import annotations
"""
Services OpenAI :
- star_insights : note STAR et 3 bullets réécrites.
- keyword_sentences : phrases courtes pour intégrer des mots manquants.
- star_table_from_resume : tableau STAR détaillé à partir d’une expérience.

Important :
- Si OPENAI_API_KEY n’est pas défini, les fonctions renvoient des structures vides
  (l’UI reste fonctionnelle sans planter).
"""

import os
from typing import Dict, List, Optional
from openai import OpenAI


def _client() -> Optional[OpenAI]:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        return OpenAI()
    except Exception:
        return None


def star_insights(cv_text: str, jd_text: str, language: str = "en") -> Dict:
    """Note STAR (0..1) + 3 bullets + suggestions + mots manquants (max 15)."""
    cli = _client()
    if cli is None:
        return {
            "star_score": None,
            "bullet_examples": [],
            "suggestions": ["Ajoutez OPENAI_API_KEY dans .env pour activer les conseils STAR."],
            "missing_keywords": [],
        }

    system = (
        "You are a concise expert resume coach. Extract STAR (Situation, Task, Action, Result) quality "
        "from resume, compare to the job description, and propose concrete bullet rewrites "
        "in the user's language."
    )
    user = f"""
Language: {language}

Resume (raw text):
{cv_text[:8000]}

Job description (raw text):
{jd_text[:8000]}

Return compact JSON with keys:
- star_score (0 to 1),
- bullet_examples (3 items, STAR-structured, tailored to JD),
- suggestions (3-5 short),
- missing_keywords (max 15, single words or short bigrams).
"""

    try:
        resp = cli.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
        text = resp.choices[0].message.content or "{}"
        import json, re
        m = re.search(r"\{[\s\S]*\}", text)
        data = json.loads(m.group(0)) if m else {}
        data.setdefault("star_score", None)
        data.setdefault("bullet_examples", [])
        data.setdefault("suggestions", [])
        data.setdefault("missing_keywords", [])
        return data
    except Exception as e:
        return {
            "star_score": None,
            "bullet_examples": [],
            "suggestions": [f"OpenAI error: {e}"],
            "missing_keywords": [],
        }


def keyword_sentences(missing: List[str], jd_text: str, language: str = "en") -> List[str]:
    """
    Génére 1 phrase courte par mot-clé manquant (max 10), contextualisée par le JD.
    Utile pour inspirer des puces concrètes dans le CV.
    """
    if not missing:
        return []
    cli = _client()
    if cli is None:
        return []

    keep = missing[:10]
    prompt = f"""
Language: {language}
Job description context:
{jd_text[:3000]}

Missing keywords (write one short resume-quality bullet per keyword, truthful, under 25 words):
{keep}
"""

    try:
        resp = cli.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Be precise, practical; write resume-quality bullets."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        text = (resp.choices[0].message.content or "").strip()
        lines = [l.strip("•- \t") for l in text.splitlines() if l.strip()]
        return lines[:10]
    except Exception:
        return []


def star_table_from_resume(cv_text: str, jd_text: str, language: str = "en") -> Dict:
    """
    Produit un tableau STAR (S/T/A/R séparés) + une réécriture alignée JD.
    """
    cli = _client()
    if cli is None:
        return {}

    prompt = f"""
Language: {language}

Pick ONE strong achievement from the resume and rewrite it into a STAR table:
- Situation (1–2 lines)
- Task (1 line)
- Action (2–3 lines)
- Result (quantified if possible)
Then provide "rewritten_bullet" aligned to the job description.

Resume:
{cv_text[:6000]}

Job description:
{jd_text[:4000]}

Return JSON keys: situation, task, actions (list), result, rewritten_bullet.
"""
    try:
        resp = cli.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You produce STAR analysis with high clarity."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        text = resp.choices[0].message.content or "{}"
        import json, re
        m = re.search(r"\{[\s\S]*\}", text)
        data = json.loads(m.group(0)) if m else {}
        data.setdefault("actions", [])
        return data
    except Exception:
        return {}
