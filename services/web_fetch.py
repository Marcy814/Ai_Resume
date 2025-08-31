from __future__ import annotations
"""
Récupération du texte depuis l’URL d’une offre (HTML -> texte).
Non utilisée par défaut dans app.py ; utile si tu veux ajouter un champ “URL de l’offre”.
"""

import re
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_url_text(url: str) -> str:
    """Retourne le texte principal de la page, sans JS/CSS."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        text = soup.get_text(" ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    except Exception:
        return ""
