"""Étape 3 – Historique des interventions et tickets de maintenance avec approbation humaine vérifiée côté serveur.

Cycle de vie d'un ticket :
  1. l'agent IA PRÉPARE un brouillon (preparer_ticket)                     -> statut « en_attente_validation »
  2. un humain autorisé l'APPROUVE (approuver_brouillon) et reçoit un jeton signé lié au contenu exact et à lui-même
  3. create_ticket(equipment_id, title, description, approval_token) vérifie le jeton et ouvre le ticket -> « ouvert »
Un brouillon peut aussi être refusé ou annulé. Création idempotente : même contenu = même ticket (pas de doublon).
Données fictives : sav/data/interventions.json (historique) et sav/data/tickets.json (créé automatiquement).
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

from sav import business_db as B
from sav import securite

DATA = Path(__file__).resolve().parent / "data"
INTERVENTIONS = DATA / "interventions.json"
TICKETS = DATA / "tickets.json"

EN_ATTENTE, OUVERT, REFUSE, ANNULE = "en_attente_validation", "ouvert", "refuse", "annule"

def _use_postgres() -> bool:
    return B.enabled() and TICKETS == DATA / "tickets.json"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- Historique
def get_equipment_history(equipment_id: str) -> list[dict]:
    """Interventions d'un équipement, de la plus récente à la plus ancienne."""
    if _use_postgres():
        return B.equipment_history(equipment_id)
    sn = equipment_id.strip().upper()
    with open(INTERVENTIONS, encoding="utf-8") as f:
        items = [i for i in json.load(f) if i["numero_serie"].upper() == sn]
    return sorted(items, key=lambda i: i["date"], reverse=True)


historique = get_equipment_history  # ancien nom


def historique_texte(numero_serie: str) -> str:
    items = get_equipment_history(numero_serie)
    if not items:
        return f"Aucune intervention enregistrée pour {numero_serie}."
    lignes = [f"Historique de {items[0]['numero_serie']} ({len(items)} intervention(s)) :"]
    for i in items:
        lignes.append(f"- {i['date']} | {i['type']} | {i['description']} (technicien : {i['technicien']}, {i['statut']})")
    return "\n".join(lignes)


# ------------------------------------------------------------------- Stockage
def _normaliser(t: dict) -> dict:
    """Met à niveau les tickets créés avant l'étape 3 (numero_serie -> equipment_id, valide -> ouvert...)."""
    if "equipment_id" not in t:
        t["equipment_id"] = t.get("numero_serie", "")
    t["numero_serie"] = t["equipment_id"]                     # alias pour l'ancienne interface
    t.setdefault("title", t.get("description", "")[:60])
    if t.get("statut") == "valide":
        t["statut"] = OUVERT
    t.setdefault("content_hash", securite.empreinte_contenu(t["equipment_id"], t["title"], t.get("description", "")))
    return t


def _charger_tickets() -> list[dict]:
    if _use_postgres():
        return B.list_tickets()
    if not TICKETS.exists():
        return []
    with open(TICKETS, encoding="utf-8") as f:
        return [_normaliser(t) for t in json.load(f)]


def _sauver_tickets(tickets: list[dict]) -> None:
    if _use_postgres():
        for ticket in tickets:
            B.save_ticket(ticket)
        return
    with open(TICKETS, "w", encoding="utf-8") as f:
        json.dump(tickets, f, ensure_ascii=False, indent=2)


def _titre(description: str) -> str:
    d = " ".join(description.split())
    return d if len(d) <= 60 else d[:57].rstrip() + "..."


def lister_tickets(statut: str | None = None) -> list[dict]:
    return [t for t in _charger_tickets() if statut is None or t["statut"] == statut]


def get_open_tickets(equipment_id: str) -> list[dict]:
    """Tickets ouverts (créés après approbation humaine) d'un équipement."""
    sn = equipment_id.strip().upper()
    return [t for t in lister_tickets(OUVERT) if t["equipment_id"].upper() == sn]


# ------------------------------------------------------------------ Brouillons (agent IA)
def preparer_ticket(numero_serie: str, description: str, classer=None) -> dict:
    """Prépare un BROUILLON : le modèle fine-tuné propose catégorie, priorité et bloquant.
    Aucun ticket n'est créé. Idempotent : un brouillon ou ticket identique existant est renvoyé tel quel."""
    from sav.garantie import verifier_garantie

    if _use_postgres():
        connu = B.get_equipment(numero_serie) is not None
    else:
        connu = verifier_garantie(numero_serie)["statut"] != "inconnu"
    if not connu:
        return {"erreur": f"Num?ro de s?rie {numero_serie} inconnu : ticket non pr?par?."}
    equipment_id, title = numero_serie.strip().upper(), _titre(description)
    empreinte = securite.empreinte_contenu(equipment_id, title, description)
    tickets = _charger_tickets()
    for t in tickets:
        if t["content_hash"] == empreinte and t["statut"] in (EN_ATTENTE, OUVERT):
            return {**t, "doublon": True}
    if classer is None:
        from sav.ticket_classifier import classer
    proposition = classer(description)
    ticket = {
        "id": f"T-{len(tickets) + 1:04d}",
        "equipment_id": equipment_id,
        "numero_serie": equipment_id,
        "title": title,
        "description": description.strip(),
        "categorie": proposition.get("categorie"),
        "priorite": proposition.get("priorite"),
        "bloquant": proposition.get("bloquant"),
        "classification_valide": bool(proposition.get("valide")),
        "content_hash": empreinte,
        "statut": EN_ATTENTE,
        "cree_le": _now(),
        "decide_le": None,
        "approuve_par": None,
    }
    if _use_postgres():
        return B.create_draft(ticket)
    tickets.append(ticket)
    _sauver_tickets(tickets)
    return ticket


def _brouillon(tickets: list[dict], ticket_id: str) -> dict | None:
    return next((t for t in tickets if t["id"] == ticket_id), None)


# ------------------------------------------------------------------ Décision humaine
def approuver_brouillon(ticket_id: str, utilisateur: str, corrections: dict | None = None) -> str | None:
    """Approbation HUMAINE : renvoie un jeton signé lié au contenu exact du brouillon et à l'utilisateur.
    Lève AccesRefuse si l'utilisateur n'a pas le droit d'approuver. Renvoie None si le brouillon n'est plus en attente.
    Les corrections (catégorie/priorité/bloquant) sont tracées."""
    securite.verifier_permission(utilisateur, "approuver")
    tickets = _charger_tickets()
    t = _brouillon(tickets, ticket_id)
    if t is None or t["statut"] != EN_ATTENTE:
        return None
    for cle in ("categorie", "priorite", "bloquant"):
        if corrections and cle in corrections and corrections[cle] != t[cle]:
            t.setdefault("corrections_humaines", {})[cle] = {"avant": t[cle], "apres": corrections[cle]}
            t[cle] = corrections[cle]
    _sauver_tickets(tickets)
    jeton = securite.creer_jeton(t["id"], t["equipment_id"], t["title"], t["description"], utilisateur)
    if _use_postgres():
        B.save_confirmation(t["id"], hashlib.sha256(jeton.encode()).hexdigest(), utilisateur,
                            int(time.time()) + securite.DUREE_JETON)
    return jeton


def _cloturer(ticket_id: str, utilisateur: str, statut: str) -> dict | None:
    securite.verifier_permission(utilisateur, "annuler")
    tickets = _charger_tickets()
    t = _brouillon(tickets, ticket_id)
    if t is None or t["statut"] != EN_ATTENTE:
        return None
    t["statut"], t["decide_le"], t["approuve_par"] = statut, _now(), utilisateur
    _sauver_tickets(tickets)
    if _use_postgres():
        B.cancel_confirmations(ticket_id)
    return t


def refuser_brouillon(ticket_id: str, utilisateur: str) -> dict | None:
    return _cloturer(ticket_id, utilisateur, REFUSE)


def annuler_brouillon(ticket_id: str, utilisateur: str) -> dict | None:
    return _cloturer(ticket_id, utilisateur, ANNULE)


# ------------------------------------------------------------------ Création (serveur)
def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> dict:
    """Crée (ouvre) le ticket. Vérifie CÔTÉ SERVEUR : signature, expiration, contenu exact, droits de l'utilisateur.
    Idempotent : rejouer le même jeton renvoie le ticket déjà ouvert, sans doublon."""
    payload = securite.verifier_jeton(approval_token, equipment_id, title, description)  # lève JetonInvalide / AccesRefuse
    tickets = _charger_tickets()
    t = _brouillon(tickets, payload["tid"])
    if t is None or t["content_hash"] != payload["h"]:
        raise securite.JetonInvalide("Aucun brouillon ne correspond à ce jeton.")
    if t["statut"] == OUVERT:
        return {**t, "doublon": True}
    if t["statut"] != EN_ATTENTE:
        raise securite.JetonInvalide(f"Le brouillon {t['id']} est « {t['statut']} » : création impossible.")
    t["statut"], t["decide_le"], t["approuve_par"] = OUVERT, _now(), payload["u"]
    _sauver_tickets(tickets)
    if _use_postgres():
        B.mark_confirmation_used(hashlib.sha256(approval_token.encode()).hexdigest())
    return t


def ticket_texte(t: dict) -> str:
    if "erreur" in t:
        return t["erreur"]
    detail = f"catégorie={t['categorie']}, priorité={t['priorite']}, bloquant={t['bloquant']}"
    if t["statut"] == OUVERT:
        return f"Ticket {t['id']} déjà OUVERT pour {t['equipment_id']} : {detail}. Aucun nouveau brouillon n'a été créé."
    debut = "Brouillon déjà existant" if t.get("doublon") else "Brouillon de ticket"
    return (f"{debut} {t['id']} préparé pour {t['equipment_id']} : {detail}. "
            f"Statut : {t['statut']} (le ticket n'est créé qu'après approbation humaine).")


def approuver_et_creer(ticket_id: str, utilisateur: str, corrections: dict | None = None) -> dict | None:
    """Parcours de l'interface : approbation humaine (jeton signé) puis création vérifiée par create_ticket.
    Renvoie None si le brouillon n'est plus en attente ; lève AccesRefuse si l'utilisateur n'a pas le droit."""
    jeton = approuver_brouillon(ticket_id, utilisateur, corrections)
    if jeton is None:
        return None
    t = _brouillon(_charger_tickets(), ticket_id)
    return create_ticket(t["equipment_id"], t["title"], t["description"], jeton)


if __name__ == "__main__":
    import sys
    print(historique_texte(sys.argv[1] if len(sys.argv) > 1 else "SN-1001"))
