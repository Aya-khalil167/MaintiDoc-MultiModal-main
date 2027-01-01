"""Étape 4 (préparation) – Comptes avec mot de passe : hachage PBKDF2-SHA256 + sel, jamais de mot de passe en clair.

Le fichier sav/data/comptes.json (non versionné) contient uniquement des empreintes.
Créer ou changer un mot de passe :   python -m sav.comptes aya
Les rôles viennent de sav/data/utilisateurs.json (sav/securite.py).
"""
import getpass
import hashlib
import hmac
import json
import secrets
import sys
from pathlib import Path

from sav import business_db as B
from sav import securite

COMPTES = Path(__file__).resolve().parent / "data" / "comptes.json"
ITERATIONS = 200_000
MIN_LONGUEUR = 8


def _hash(mot_de_passe: str, sel: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", mot_de_passe.encode(), sel, ITERATIONS).hex()


def _charger() -> dict:
    if not COMPTES.exists():
        return {}
    with open(COMPTES, encoding="utf-8") as f:
        return json.load(f)


def definir_mot_de_passe(utilisateur: str, mot_de_passe: str) -> None:
    if utilisateur not in securite.liste_utilisateurs():
        raise securite.AccesRefuse(f"Utilisateur inconnu : {utilisateur!r}.")
    if len(mot_de_passe) < MIN_LONGUEUR:
        raise ValueError(f"Mot de passe trop court (minimum {MIN_LONGUEUR} caractères).")
    sel = secrets.token_bytes(16)
    comptes = _charger()
    compte = {"sel": sel.hex(), "hash": _hash(mot_de_passe, sel)}
    if B.enabled() and COMPTES == Path(__file__).resolve().parent / "data" / "comptes.json":
        B.save_user_credentials(utilisateur, compte["sel"], compte["hash"])
        return
    comptes[utilisateur] = compte
    COMPTES.parent.mkdir(parents=True, exist_ok=True)
    with open(COMPTES, "w", encoding="utf-8") as f:
        json.dump(comptes, f, indent=2)


def authentifier(utilisateur: str, mot_de_passe: str) -> bool:
    """Vrai si le couple est valide. Le temps de calcul est le même pour un compte inconnu (pas de fuite)."""
    if B.enabled() and COMPTES == Path(__file__).resolve().parent / "data" / "comptes.json":
        compte = B.user_credentials(utilisateur)
        if compte:
            compte = {"sel": compte["password_salt"], "hash": compte["password_hash"]}
        else:
            compte = None
    else:
        compte = _charger().get(utilisateur)
    sel = bytes.fromhex(compte["sel"]) if compte else b"\x00" * 16
    attendu = compte["hash"] if compte else "0" * 64
    ok = hmac.compare_digest(_hash(mot_de_passe, sel), attendu)
    return bool(compte) and ok


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage : python -m sav.comptes <utilisateur>")
    mdp = getpass.getpass(f"Nouveau mot de passe pour {sys.argv[1]} : ")
    if mdp != getpass.getpass("Confirmer : "):
        sys.exit("Les deux mots de passe sont différents.")
    definir_mot_de_passe(sys.argv[1], mdp)
    print("Mot de passe enregistré (empreinte seulement) dans sav/data/comptes.json")
