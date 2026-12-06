"""Étape 5 — Outil de vérification de garantie (@tool) utilisé par l'agent vérificateur.

Les données viennent de sav/data/garanties.json (données fictives pour l'activité).

Test rapide :
    python -m sav.garantie SN-1001
"""
import calendar
import json
import sys
from datetime import date

from langchain_core.tools import tool

from sav import config as C


def _ajouter_mois(d: date, mois: int) -> date:
    """Ajoute des mois à une date (en gardant un jour valide : 31 janvier + 1 mois = 28/29 février)."""
    m = d.month - 1 + mois
    annee, mois_final = d.year + m // 12, m % 12 + 1
    return date(annee, mois_final, min(d.day, calendar.monthrange(annee, mois_final)[1]))


def _charger() -> dict[str, dict]:
    with open(C.WARRANTY_FILE, encoding="utf-8") as f:
        return {p["numero_serie"].upper(): p for p in json.load(f)}


def verifier_garantie(numero_serie: str, date_reference: date | None = None) -> dict:
    """Retourne le statut de garantie d'un produit (fonction Python simple, facile à tester)."""
    aujourd_hui = date_reference or date.today()
    produit = _charger().get(numero_serie.strip().upper())
    if produit is None:
        return {"numero_serie": numero_serie, "statut": "inconnu"}
    fin = _ajouter_mois(date.fromisoformat(produit["date_achat"]), produit["duree_garantie_mois"])
    jours = (fin - aujourd_hui).days
    return {
        "numero_serie": produit["numero_serie"],
        "produit": produit["produit"],
        "date_achat": produit["date_achat"],
        "fin_garantie": fin.isoformat(),
        "statut": "sous garantie" if jours >= 0 else "hors garantie",
        "jours_restants": max(jours, 0),
    }


@tool
def verifier_garantie_produit(numero_serie: str) -> str:
    """Vérifie si un produit est encore sous garantie à partir de son numéro de série (ex. SN-1001).
    Renvoie le produit, la date d'achat, la date de fin de garantie et le statut."""
    r = verifier_garantie(numero_serie)
    if r["statut"] == "inconnu":
        return f"Numéro de série {numero_serie} introuvable dans la base des garanties."
    return (f"Produit : {r['produit']} (n° {r['numero_serie']}). Acheté le {r['date_achat']}. "
            f"Fin de garantie : {r['fin_garantie']}. Statut : {r['statut'].upper()}"
            + (f" ({r['jours_restants']} jours restants)." if r["statut"] == "sous garantie" else "."))


if __name__ == "__main__":
    print(verifier_garantie_produit.invoke({"numero_serie": sys.argv[1] if len(sys.argv) > 1 else "SN-1001"}))