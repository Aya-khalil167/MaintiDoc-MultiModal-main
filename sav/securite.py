"""Étape 3 – Sécurité du workflow de tickets : utilisateurs, rôles et jetons d'approbation signés (HMAC).

Principe : l'agent IA ne peut que PRÉPARER un brouillon. Seul un humain autorisé obtient un jeton d'approbation,
signé par le serveur et lié (1) au contenu exact du ticket et (2) à l'utilisateur. Le serveur refuse de créer le
ticket si le jeton est absent, falsifié, expiré, ou si le contenu a été modifié depuis l'approbation.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
UTILISATEURS = DATA / "utilisateurs.json"      # {"aya": "technicien", ...}
SECRET_FILE = DATA / ".secret"                 # généré automatiquement, jamais versionné
DUREE_JETON = 15 * 60                          # secondes

PERMISSIONS = {
    "technicien": {"lire", "brouillon", "approuver", "annuler"},
    "lecteur": {"lire"},
}


class AccesRefuse(Exception):
    """L'utilisateur n'a pas le droit d'effectuer cette action."""


class JetonInvalide(Exception):
    """Jeton d'approbation absent, falsifié, expiré ou ne correspondant pas au contenu."""


def _secret() -> bytes:
    """Secret de signature : variable d'environnement SAV_SECRET, sinon fichier local non versionné."""
    env = os.getenv("SAV_SECRET")
    if env:
        return env.encode()
    if not SECRET_FILE.exists():
        SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        SECRET_FILE.write_text(secrets.token_hex(32))
    return SECRET_FILE.read_text().strip().encode()


# ---------------------------------------------------------------- utilisateurs
def liste_utilisateurs() -> dict:
    from sav import business_db as B
    if B.enabled() and UTILISATEURS == DATA / "utilisateurs.json":
        return B.user_roles()
    with open(UTILISATEURS, encoding="utf-8") as f:
        return json.load(f)


def verifier_permission(utilisateur: str, action: str) -> None:
    role = liste_utilisateurs().get(utilisateur)
    if role is None:
        raise AccesRefuse(f"Utilisateur inconnu : {utilisateur!r}.")
    from sav import business_db as B
    if B.enabled() and UTILISATEURS == DATA / "utilisateurs.json":
        autorisations = B.role_permissions(role)
    else:
        autorisations = PERMISSIONS.get(role, set())
    if action not in autorisations:
        raise AccesRefuse(f"Le r?le ? {role} ? n'est pas autoris? ? ? {action} ?.")


# ------------------------------------------------------------- jetons d'approbation
def empreinte_contenu(equipment_id: str, title: str, description: str) -> str:
    """Empreinte SHA-256 du contenu exact d'un ticket (insensible aux espaces et à la casse du numéro de série)."""
    norm = {"equipment_id": equipment_id.strip().upper(),
            "title": re.sub(r"\s+", " ", title).strip(),
            "description": re.sub(r"\s+", " ", description).strip()}
    return hashlib.sha256(json.dumps(norm, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(txt: str) -> bytes:
    return base64.urlsafe_b64decode(txt + "=" * (-len(txt) % 4))


def _signature(corps: str) -> str:
    return hmac.new(_secret(), corps.encode(), hashlib.sha256).hexdigest()


def creer_jeton(ticket_id: str, equipment_id: str, title: str, description: str, utilisateur: str,
                maintenant: float | None = None) -> str:
    """Jeton signé, délivré après une approbation humaine (l'utilisateur doit avoir le droit « approuver »)."""
    verifier_permission(utilisateur, "approuver")
    t = time.time() if maintenant is None else maintenant
    payload = {"typ": "approval", "tid": ticket_id, "h": empreinte_contenu(equipment_id, title, description),
               "u": utilisateur, "exp": int(t + DUREE_JETON), "jti": secrets.token_hex(8)}
    corps = _b64(json.dumps(payload, sort_keys=True).encode())
    return f"{corps}.{_signature(corps)}"


def verifier_jeton(jeton: str, equipment_id: str, title: str, description: str,
                   maintenant: float | None = None) -> dict:
    """Vérifie signature, expiration, contenu exact et droits de l'utilisateur. Renvoie le contenu du jeton."""
    if not jeton or "." not in jeton:
        raise JetonInvalide("Jeton d'approbation absent ou mal formé.")
    corps, sig = jeton.rsplit(".", 1)
    if not hmac.compare_digest(sig, _signature(corps)):
        raise JetonInvalide("Signature du jeton invalide.")
    try:
        payload = json.loads(_unb64(corps))
    except Exception:
        raise JetonInvalide("Jeton illisible.")
    t = time.time() if maintenant is None else maintenant
    if payload.get("typ") != "approval":
        raise JetonInvalide("Ce jeton n'est pas un jeton d'approbation.")
    if payload.get("exp", 0) < t:
        raise JetonInvalide("Jeton expiré : l'approbation doit être renouvelée.")
    if payload.get("h") != empreinte_contenu(equipment_id, title, description):
        raise JetonInvalide("Le contenu du ticket a changé depuis l'approbation.")
    verifier_permission(payload["u"], "approuver")   # droits revérifiés côté serveur au moment de la création
    return payload


# ------------------------------------------------------------- jetons de session (API)
DUREE_SESSION = 8 * 3600


def creer_session(utilisateur: str, maintenant: float | None = None) -> str:
    """Jeton de session signé, remis après une authentification réussie (mot de passe)."""
    if utilisateur not in liste_utilisateurs():
        raise AccesRefuse(f"Utilisateur inconnu : {utilisateur!r}.")
    t = time.time() if maintenant is None else maintenant
    payload = {"typ": "session", "u": utilisateur, "exp": int(t + DUREE_SESSION), "jti": secrets.token_hex(8)}
    corps = _b64(json.dumps(payload, sort_keys=True).encode())
    return f"{corps}.{_signature(corps)}"


def verifier_session(jeton: str, maintenant: float | None = None) -> str:
    """Renvoie le nom d'utilisateur si le jeton de session est valide (signature, expiration, type, compte existant)."""
    if not jeton or "." not in jeton:
        raise JetonInvalide("Session absente ou mal formée.")
    corps, sig = jeton.rsplit(".", 1)
    if not hmac.compare_digest(sig, _signature(corps)):
        raise JetonInvalide("Signature de session invalide.")
    try:
        payload = json.loads(_unb64(corps))
    except Exception:
        raise JetonInvalide("Session illisible.")
    t = time.time() if maintenant is None else maintenant
    if payload.get("typ") != "session":
        raise JetonInvalide("Ce jeton n'est pas un jeton de session.")
    if payload.get("exp", 0) < t:
        raise JetonInvalide("Session expirée : reconnectez-vous.")
    if payload["u"] not in liste_utilisateurs():
        raise JetonInvalide("Compte supprimé.")
    return payload["u"]
