"""Serveur MCP (transport Streamable HTTP) : RAG multimodal (étape 4) + outils de maintenance (étape D).

Lancement :
    python -m sav.mcp_server
Le serveur écoute sur http://127.0.0.1:8000/mcp (voir sav/config.py).
"""
from mcp.server.fastmcp import FastMCP

from sav import config as C
from sav.maintenance import historique_texte, preparer_ticket, ticket_texte
from sav.rag import rag_search

mcp = FastMCP("sav-maintenance", host=C.MCP_HOST, port=C.MCP_PORT)


@mcp.tool()
def rag_multimodal(question: str) -> str:
    """Recherche dans la documentation technique indexée (texte, tableaux, schémas et photos).
    À utiliser pour trouver une procédure de dépannage, une valeur, un code d'erreur ou un schéma.
    Renvoie les passages pertinents avec leur page, et les images avec leur description."""
    return rag_search(question)


@mcp.tool()
def historique_equipement(numero_serie: str) -> str:
    """Consulte l'historique des interventions d'un équipement à partir de son numéro de série (ex. SN-1001).
    Renvoie les dernières interventions : date, type, description, technicien."""
    return historique_texte(numero_serie)


@mcp.tool()
def preparer_ticket_maintenance(numero_serie: str, description: str) -> str:
    """Prépare un BROUILLON de ticket de maintenance pour un équipement (numéro de série + description du problème).
    Le modèle fine-tuné propose la catégorie, la priorité et si le problème est bloquant.
    Le ticket n'est PAS créé : il reste en attente de validation humaine."""
    return ticket_texte(preparer_ticket(numero_serie, description))


if __name__ == "__main__":
    from sav.ingest_chroma import _clip_model, _text_model
    print("Chargement des modèles d'embeddings (une seule fois)…")
    _text_model()
    _clip_model()
    print(f"Serveur MCP sur {C.MCP_URL}  (Ctrl+C pour arrêter)")
    mcp.run(transport="streamable-http")