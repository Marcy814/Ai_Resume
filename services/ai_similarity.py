from __future__ import annotations

import os
import math
from typing import List
from openai import OpenAI

_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")


def _client() -> OpenAI | None:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        return OpenAI()
    except Exception:
        return None


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def semantic_similarity(a: str, b: str) -> float:
    """Similarité sémantique via embeddings OpenAI (retour [0..1])."""
    cli = _client()
    if cli is None:
        return 0.0
    try:
        emb = cli.embeddings.create(model=_MODEL, input=[a, b])
        va = emb.data[0].embedding
        vb = emb.data[1].embedding
        return float(_cosine(va, vb))
    except Exception:
        return 0.0
