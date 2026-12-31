"""Étape 3 – Politique d'outils : ce que l'agent IA a le droit d'appeler.

L'agent ne reçoit qu'une LISTE BLANCHE d'outils MCP. `create_ticket` n'y figure pas : l'agent peut seulement
préparer un brouillon ; la création exige un jeton d'approbation que seul un humain autorisé peut obtenir.
"""
OUTILS_AGENT = {"rag_multimodal", "get_equipment_history", "get_open_tickets", "prepare_ticket_draft"}
OUTILS_INTERDITS_A_L_AGENT = {"create_ticket"}


def filtrer_outils(tools):
    """Ne garde que les outils autorisés pour l'agent (liste blanche)."""
    return [t for t in tools if t.name in OUTILS_AGENT]
