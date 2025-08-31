from __future__ import annotations
"""
Intégration Affinda (ATS vendor) — parsing CV & JD.

Important :
- Nécessite AFFINDA_API_KEY dans l’environnement (voir .env.example).
- parse_jd_affinda renvoie None si l’endpoint JD n’est pas dispo (404 sur certains plans).
"""

import os
import requests

AFFINDA_RESUME_URL = "https://api.affinda.com/v2/resumes"
AFFINDA_JD_URL = "https://api.affinda.com/v2/jobDescriptions"


def _headers() -> dict:
    key = os.getenv("AFFINDA_API_KEY")
    if not key:
        raise RuntimeError("AFFINDA_API_KEY manquante dans l'environnement (.env).")
    return {"Authorization": f"Bearer {key}"}


def parse_resume_affinda(file_bytes: bytes, filename: str) -> dict:
    """Envoie le CV (binaire) à l’API Affinda et retourne le JSON de parsing."""
    r = requests.post(
        AFFINDA_RESUME_URL,
        headers=_headers(),
        files={"file": (filename, file_bytes)},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def parse_jd_affinda(text: str) -> dict | None:
    """
    Envoie le texte de l’offre au parsing Affinda.
    Si l’API renvoie 404 (plan sans JD parsing), on retourne None pour laisser l’UI continuer.
    """
    r = requests.post(
        AFFINDA_JD_URL,
        headers=_headers(),
        json={"url": None, "data": text},
        timeout=60,
    )
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()
