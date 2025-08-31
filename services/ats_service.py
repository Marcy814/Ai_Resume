from __future__ import annotations

import re
from typing import Dict, List

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\d[\d \-\(\)]{7,}\d")

SECTION_HEADINGS = [
    "experience", "work experience", "expérience", "professional experience",
    "education", "éducation", "formation",
    "skills", "compétences", "technical skills",
    "projects", "projets",
]

BULLET_RE = re.compile(r"^(?:[-•\u2022\u25CF\u25A0\*]|\d+\.)\s+", re.MULTILINE)


def extract_contacts(text: str) -> Dict:
    emails = EMAIL_RE.findall(text)
    phones = PHONE_RE.findall(text)
    return {
        "emails": list(dict.fromkeys(emails)),
        "phones": list(dict.fromkeys(phones)),
    }


def split_sections(text: str) -> Dict[str, str]:
    """Découpe grossière par titres de section connus."""
    lower = text.lower()
    positions: list[tuple[int, str]] = []
    for h in SECTION_HEADINGS:
        idx = lower.find(h)
        if idx != -1:
            positions.append((idx, h))
    positions.sort()
    if not positions:
        return {"all": text}

    sections: Dict[str, str] = {}
    for i, (start, heading) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        sections[heading] = text[start:end].strip()
    return sections


def extract_bullets(section_text: str) -> List[str]:
    lines = [l.strip() for l in section_text.splitlines() if l.strip()]
    out: List[str] = []
    for line in lines:
        if BULLET_RE.match(line):
            out.append(BULLET_RE.sub("", line))
    return out


def ats_preview(cv_text: str) -> Dict:
    contacts = extract_contacts(cv_text)
    sections = split_sections(cv_text)
    bullets: Dict[str, List[str]] = {}
    for name, sec in sections.items():
        bs = extract_bullets(sec)
        if bs:
            bullets[name] = bs[:10]
    hints: List[str] = []
    if not contacts.get("emails"):
        hints.append("Aucune adresse e-mail détectée.")
    if not contacts.get("phones"):
        hints.append("Aucun numéro de téléphone détecté.")
    if len(sections) <= 1:
        hints.append("Sections non reconnues (ajoute des titres: EXPERIENCE, EDUCATION, SKILLS, PROJECTS).")

    return {
        "contacts": contacts,
        "sections_found": list(sections.keys()),
        "bullets": bullets,
        "hints": hints,
    }
