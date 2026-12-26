"""Étape D – Historique des interventions et tickets de maintenance (validation humaine obligatoire).

Les données sont fictives : sav/data/interventions.json (historique) et sav/data/tickets.json (créé automatiquement).
Un ticket préparé par l'IA reste "en_attente_validation" : seul un humain (interface) peut le valider ou le refuser.
"""
import json
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
INTERVENTIONS = DATA / "interventions.json"
TICKETS = DATA / "tickets.json"

EN_ATTENTE, VALIDE, REFUSE = "en_attente_validation", "valide", "refuse"


# ---------------------------------------------------------------- Historique
def historique(numero_serie: str) -> list[dict]:
    """Interventions d'un équipement, de la plus récente à la plus ancienne."""
    sn = numero_serie.strip().upper()
    with open(INTERVENTIONS, encoding="utf-8") as f:
        items = [i for i in json.load(f) if i["numero_serie"].upper() == sn]
    return sorted(items, key=lambda i: i["date"], reverse=True)


def historique_texte(numero_serie: str) -> str:
    items = historique(numero_serie)
    if not items:
        return f"Aucune intervention enregistrée pour {numero_serie}."
    lignes = [f"Historique de {items[0]['numero_serie']} ({len(items)} intervention(s)) :"]
    for i in items:
        lignes.append(f"- {i['date']} | {i['type']} | {i['description']} (technicien : {i['technicien']}, {i['statut']})")
    return "\n".join(lignes)


# ------------------------------------------------------------------- Tickets
def _charger_tickets() -> list[dict]:
    if not TICKETS.exists():
        return []
    with open(TICKETS, encoding="utf-8") as f:
        return json.load(f)


def _sauver_tickets(tickets: list[dict]) -> None:
    with open(TICKETS, "w", encoding="utf-8") as f:
        json.dump(tickets, f, ensure_ascii=False, indent=2)


def preparer_ticket(numero_serie: str, description: str, classer=None) -> dict:
    """Prépare un BROUILLON de ticket : le modèle fine-tuné propose catégorie, priorité et bloquant.
    Le ticket n'est pas actif tant qu'un humain ne l'a pas validé."""
    from sav.garantie import verifier_garantie

    if verifier_garantie(numero_serie)["statut"] == "inconnu":
        return {"erreur": f"Numéro de série {numero_serie} inconnu : ticket non préparé."}
    if classer is None:
        from sav.ticket_classifier import classer
    proposition = classer(description)
    tickets = _charger_tickets()
    ticket = {
        "id": f"T-{len(tickets) + 1:04d}",
        "numero_serie": numero_serie.strip().upper(),
        "description": description.strip(),
        "categorie": proposition.get("categorie"),
        "priorite": proposition.get("priorite"),
        "bloquant": proposition.get("bloquant"),
        "classification_valide": bool(proposition.get("valide")),
        "statut": EN_ATTENTE,
        "cree_le": datetime.now().isoformat(timespec="seconds"),
        "decide_le": None,
    }
    tickets.append(ticket)
    _sauver_tickets(tickets)
    return ticket


def lister_tickets(statut: str | None = None) -> list[dict]:
    return [t for t in _charger_tickets() if statut is None or t["statut"] == statut]


def decider_ticket(ticket_id: str, accepte: bool, corrections: dict | None = None) -> dict | None:
    """Décision HUMAINE : valide (avec corrections éventuelles) ou refuse un ticket en attente.
    Renvoie None si le ticket est introuvable ou déjà traité. Les corrections sont tracées."""
    tickets = _charger_tickets()
    for t in tickets:
        if t["id"] == ticket_id and t["statut"] == EN_ATTENTE:
            if accepte and corrections:
                for cle in ("categorie", "priorite", "bloquant"):
                    if cle in corrections and corrections[cle] != t[cle]:
                        t.setdefault("corrections_humaines", {})[cle] = {"avant": t[cle], "apres": corrections[cle]}
                        t[cle] = corrections[cle]
            t["statut"] = VALIDE if accepte else REFUSE
            t["decide_le"] = datetime.now().isoformat(timespec="seconds")
            _sauver_tickets(tickets)
            return t
    return None


def ticket_texte(t: dict) -> str:
    if "erreur" in t:
        return t["erreur"]
    return (f"Brouillon de ticket {t['id']} préparé pour {t['numero_serie']} : "
            f"catégorie={t['categorie']}, priorité={t['priorite']}, bloquant={t['bloquant']}. "
            f"Statut : EN ATTENTE DE VALIDATION HUMAINE (le ticket n'est pas encore créé).")


if __name__ == "__main__":
    import sys
    print(historique_texte(sys.argv[1] if len(sys.argv) > 1 else "SN-1001"))
