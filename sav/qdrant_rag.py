"""Recherche sémantique BGE-M3, lexicale BM25-like, visuelle CLIP et fusion RRF."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from sav import config as C

RRF_K = 60
TOKEN_RE = re.compile(r"[\wÀ-ÿ]+", re.UNICODE)


@lru_cache(maxsize=1)
def _models():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(C.EMBED_MODEL, device="cpu"), SentenceTransformer(C.CLIP_MODEL, device="cpu")


@lru_cache(maxsize=1)
def _client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=C.QDRANT_URL, api_key=C.QDRANT_API_KEY, timeout=20)


def _query(collection: str, vector: list[float], limit: int) -> list[dict]:
    points = _client().query_points(collection, query=vector, limit=limit, with_payload=True).points
    return [{"id": str(point.id), "payload": point.payload or {}, "score": float(point.score)} for point in points]


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def _lexical(question: str, limit: int) -> list[dict]:
    """Calcul de type BM25 sur le petit corpus local, avec longueur et IDF."""
    client = _client()
    if not client.collection_exists(C.QDRANT_COLLECTION_TEXT):
        return []
    passages, offset = [], None
    while True:
        batch, offset = client.scroll(C.QDRANT_COLLECTION_TEXT, limit=512, offset=offset,
                                      with_payload=True, with_vectors=False)
        passages.extend(batch)
        if offset is None:
            break
    query_terms = set(_tokens(question))
    docs = [(str(point.id), point.payload or {}, _tokens((point.payload or {}).get("text", "")))
            for point in passages]
    if not docs or not query_terms:
        return []
    df = Counter(term for term in query_terms for _, _, terms in docs if term in set(terms))
    average_length = sum(len(terms) for _, _, terms in docs) / len(docs) or 1
    scored = []
    for point_id, payload, terms in docs:
        counts = Counter(terms)
        score = 0.0
        for term in query_terms:
            frequency = counts[term]
            if frequency:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * len(terms) / average_length))
        if score > 0:
            scored.append({"id": point_id, "payload": payload, "score": score})
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit]


def _rrf(lists: list[list[dict]]) -> list[dict]:
    fused = {}
    for results in lists:
        for rank, item in enumerate(results, start=1):
            key = item["id"]
            if key not in fused:
                fused[key] = {**item, "rrf": 0.0}
            fused[key]["rrf"] += 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda item: item["rrf"], reverse=True)


def rechercher(question: str, limit: int = 8, image_path: str | None = None) -> list[dict]:
    """Retourne passages fusionnés et pages sourcées, ou une liste vide si les collections sont vides."""
    client = _client()
    if not client.collection_exists(C.QDRANT_COLLECTION_TEXT):
        return []
    text_model, clip_model = _models()
    semantic_vector = text_model.encode(question, normalize_embeddings=True, show_progress_bar=False).tolist()
    semantic = _query(C.QDRANT_COLLECTION_TEXT, semantic_vector, limit * 3)
    lexical = _lexical(question, limit * 3)
    from PIL import Image
    visual_input = Image.open(image_path).convert("RGB") if image_path else question
    visual_vector = clip_model.encode(visual_input, normalize_embeddings=True, show_progress_bar=False).tolist()
    visual = (_query(C.QDRANT_COLLECTION_IMAGES, visual_vector, limit * 2)
              if client.collection_exists(C.QDRANT_COLLECTION_IMAGES) else [])
    return _rrf([semantic, lexical, visual])[:limit]


def contexte(question: str, image_path: str | None = None, limit: int = 8) -> str:
    return formater(rechercher(question, limit=limit, image_path=image_path))


def formater(results: list[dict]) -> str:
    if not results:
        return "Aucun résultat vérifié dans l'index Qdrant."
    blocks = []
    for item in results:
        payload = item["payload"]
        citation = f"[{payload.get('document', 'document inconnu')} p.{payload.get('page', '?')}]"
        if payload.get("text"):
            blocks.append(f"{citation} {payload.get('source_url', '')}\n{payload['text']}")
        elif payload.get("image_path"):
            blocks.append(f"{citation} figure indexée : {Path(payload['image_path']).name}")
    return "\n\n---\n\n".join(blocks) if blocks else "Aucun résultat vérifié dans l'index Qdrant."
