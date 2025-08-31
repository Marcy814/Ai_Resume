from __future__ import annotations
"""
Lecture robuste de fichiers utilisateurs (PDF / DOCX / TXT) pour en extraire du texte brut.

Notes :
- Streamlit fournit un objet avec .type et .read().
- On privilégie pdfplumber pour PDF (qualité d’extraction correcte).
- Pour DOCX, docx2txt sait lire depuis un buffer BytesIO.
"""

import io
import pdfplumber
import docx2txt

SUPPORTED_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
}


def read_any(file) -> str:
    """Retourne le texte brut, quel que soit le type pris en charge."""
    kind = getattr(file, "type", "")
    raw = file.read()

    if kind == "application/pdf":
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(pages)

    if kind == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        tmp = io.BytesIO(raw)
        return docx2txt.process(tmp)

    # Fallback : texte brut (UTF-8)
    try:
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        # Dernier recours
        return str(raw)
