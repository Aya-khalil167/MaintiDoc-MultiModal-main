"""Étape 3 — Outil RAG multimodal : cherche dans le texte, les tableaux et les images (ChromaDB).

Deux niveaux :
  - rag_search(question)  : fonction Python simple (réutilisée par le serveur MCP à l'étape 4) ;
  - rag_multimodal        : le même traitement exposé comme @tool LangChain.

Test rapide :
    python -m sav.rag "Combien de têtes d'attention utilise le Transformer ?"
"""
import sys

from langchain_core.tools import tool

from sav import config as C
from sav.ingest_chroma import _clip_model, embed_texts, get_collections


def embed_clip_text(query: str) -> list[float]:
    """Vecteur CLIP d'une requête texte (CLIP comprend surtout l'anglais)."""
    return _clip_model().encode(query, normalize_embeddings=True, show_progress_bar=False).tolist()


def _query(collection, vec, k: int) -> list[dict]:
    if collection.count() == 0:
        return []
    r = collection.query(query_embeddings=[vec], n_results=min(k, collection.count()),
                         include=["documents", "metadatas", "distances"])
    return [{"text": d, "meta": m, "distance": dist}
            for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def search_text(question: str, k: int = 4) -> list[dict]:
    """Passages de texte et tableaux les plus proches de la question."""
    col_text, _ = get_collections()
    return _query(col_text, embed_texts([question])[0], k)


def search_images(question: str, k: int = 2) -> list[dict]:
    """Images les plus proches de la question (recherche visuelle CLIP)."""
    _, col_img = get_collections()
    return _query(col_img, embed_clip_text(question), k)


def rag_search(question: str, k_text: int = 4, k_images: int = 2, image_path: str | None = None) -> str:
    """Recherche Qdrant (sémantique + lexicale + CLIP), puis compatibilité Chroma si absent."""
    try:
        from sav.qdrant_rag import formater, rechercher
        resultats = rechercher(question, limit=max(k_text + k_images, 1), image_path=image_path)
        if resultats:
            return formater(resultats)
    except Exception as error:
        print(f"[rag] Qdrant indisponible, repli Chroma : {type(error).__name__}")
    blocs = []
    for r in search_text(question, k_text):
        m = r["meta"]
        blocs.append(f"[{m.get('source')} p.{m.get('page')} | {m.get('type')}]\n{r['text'][:1500]}")
    for r in search_images(question, k_images):
        m = r["meta"]
        blocs.append(f"[IMAGE {m.get('source')} p.{m.get('page')}] fichier : {m.get('image_path')}\n"
                     f"description : {m.get('caption')}")
    return "\n\n---\n\n".join(blocs) or "Aucun résultat dans la base documentaire."


@tool
def rag_multimodal(question: str) -> str:
    """Recherche dans la documentation technique indexée (texte, tableaux, schémas et photos).
    À utiliser pour trouver une procédure de dépannage, une valeur, un code d'erreur ou un schéma."""
    return rag_search(question)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Combien de têtes d'attention utilise le Transformer ?"
    print(rag_search(q))
