"""Serveur MCP (transport Streamable HTTP) : RAG multimodal + outils de maintenance (étape 3 : create_ticket protégé par jeton d'approbation).

Lancement :
    python -m sav.mcp_server
Le serveur écoute sur http://127.0.0.1:8000/mcp (voir sav/config.py).
"""
from mcp.server.fastmcp import FastMCP

from sav import config as C
from sav import maintenance as MT
from sav.rag import rag_search
from sav.securite import AccesRefuse, JetonInvalide

mcp = FastMCP("sav-maintenance", host=C.MCP_HOST, port=C.MCP_PORT)


@mcp.tool()
def rag_multimodal(question: str) -> str:
    """Recherche dans la documentation technique indexée (texte, tableaux, schémas et photos).
    À utiliser pour trouver une procédure de dépannage, une valeur, un code d'erreur ou un schéma.
    Renvoie les passages pertinents avec leur page, et les images avec leur description."""
    return rag_search(question)


@mcp.tool()
def get_equipment_history(equipment_id: str) -> str:
    """Consulte l'historique des interventions d'un équipement à partir de son identifiant (numéro de série, ex. SN-1001).
    Renvoie les dernières interventions : date, type, description, technicien."""
    return MT.historique_texte(equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> str:
    """Liste les tickets de maintenance OUVERTS d'un équipement (numéro de série, ex. SN-1001).
    Les brouillons en attente d'approbation ne sont pas des tickets ouverts."""
    tickets = MT.get_open_tickets(equipment_id)
    if not tickets:
        return f"Aucun ticket ouvert pour {equipment_id}."
    lignes = [f"Tickets ouverts pour {equipment_id.strip().upper()} ({len(tickets)}) :"]
    for t in tickets:
        lignes.append(f"- {t['id']} | {t['title']} | catégorie={t['categorie']}, priorité={t['priorite']}, "
                      f"bloquant={t['bloquant']} (approuvé par {t['approuve_par']})")
    return "\n".join(lignes)


@mcp.tool()
def prepare_ticket_draft(equipment_id: str, description: str) -> str:
    """Prépare un BROUILLON de ticket de maintenance (numéro de série + description du problème).
    Le modèle fine-tuné propose la catégorie, la priorité et si le problème est bloquant.
    Le ticket n'est PAS créé : il reste en attente d'approbation par un humain autorisé."""
    return MT.ticket_texte(MT.preparer_ticket(equipment_id, description))


@mcp.tool()
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> str:
    """Crée un ticket de maintenance. Exige un jeton d'approbation (approval_token) délivré à un humain autorisé
    après validation du brouillon : le serveur vérifie la signature, l'expiration, le contenu exact et les droits
    de l'utilisateur. Sans jeton valide, rien n'est créé. Un même jeton ne crée jamais deux tickets."""
    try:
        t = MT.create_ticket(equipment_id, title, description, approval_token)
    except (JetonInvalide, AccesRefuse) as e:
        return f"REFUSÉ : {e}"
    if t.get("doublon"):
        return f"Ticket {t['id']} déjà ouvert pour {t['equipment_id']} (aucun doublon créé)."
    return f"Ticket {t['id']} ouvert pour {t['equipment_id']} (approuvé par {t['approuve_par']})."


if __name__ == "__main__":
    from sav.ingest_chroma import _clip_model, _text_model
    print("Chargement des modèles d'embeddings (une seule fois)…")
    _text_model()
    _clip_model()
    print(f"Serveur MCP sur {C.MCP_URL}  (Ctrl+C pour arrêter)")
    mcp.run(transport="streamable-http")