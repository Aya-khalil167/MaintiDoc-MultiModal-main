"""Étape 4 — Serveur MCP (transport Streamable HTTP) qui expose le RAG multimodal.

Lancement :
    python -m sav.mcp_server
Le serveur écoute sur http://127.0.0.1:8000/mcp (voir sav/config.py).
"""
from mcp.server.fastmcp import FastMCP

from sav import config as C
from sav.rag import rag_search

mcp = FastMCP("sav-rag-multimodal", host=C.MCP_HOST, port=C.MCP_PORT)


@mcp.tool()
def rag_multimodal(question: str) -> str:
    """Recherche dans la documentation technique indexée (texte, tableaux, schémas et photos).
    À utiliser pour trouver une procédure de dépannage, une valeur, un code d'erreur ou un schéma.
    Renvoie les passages pertinents avec leur page, et les images avec leur description."""
    return rag_search(question)


if __name__ == "__main__":
    from sav.ingest_chroma import _clip_model, _text_model
    print("Chargement des modèles d'embeddings (une seule fois)…")
    _text_model()
    _clip_model()
    print(f"Serveur MCP sur {C.MCP_URL}  (Ctrl+C pour arrêter)")
    mcp.run(transport="streamable-http")