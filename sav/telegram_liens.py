"""Étape 4 – Liaison des comptes de messagerie (Telegram) aux identités autorisées.

Principe : aucun mot de passe ne transite par Telegram. L'utilisateur, déjà connecté à l'API, demande un CODE à
usage unique (valable 10 min) ; il l'envoie au bot (/start CODE). Le serveur enregistre alors
telegram_id -> utilisateur dans sav/data/telegram.json (non versionné). Les droits restent ceux du compte lié.
"""
import json
import secrets
import time
from pathlib import Path

from sav import securite

LIENS = Path(__file__).resolve().parent / "data" / "telegram.json"
DUREE_CODE = 10 * 60
ESSAIS_MAX, FENETRE_S = 10, 60

_codes: dict[str, tuple[str, float]] = {}      # code -> (utilisateur, expiration)  (en mémoire, usage unique)
_essais: list[float] = []


def _charger() -> dict:
    if not LIENS.exists():
        return {}
    with open(LIENS, encoding="utf-8") as f:
        return json.load(f)


def _sauver(liens: dict) -> None:
    LIENS.parent.mkdir(parents=True, exist_ok=True)
    with open(LIENS, "w", encoding="utf-8") as f:
        json.dump(liens, f, indent=2)


def creer_code(utilisateur: str, maintenant: float | None = None) -> str:
    if utilisateur not in securite.liste_utilisateurs():
        raise securite.AccesRefuse(f"Utilisateur inconnu : {utilisateur!r}.")
    t = time.time() if maintenant is None else maintenant
    code = f"{secrets.randbelow(1_000_000):06d}"
    _codes[code] = (utilisateur, t + DUREE_CODE)
    return code


def lier(code: str, telegram_id: int, maintenant: float | None = None) -> str:
    """Consomme le code et lie le compte Telegram. Lève JetonInvalide si le code est faux, expiré ou déjà utilisé."""
    t = time.time() if maintenant is None else maintenant
    _essais[:] = [x for x in _essais if t - x < FENETRE_S]
    if len(_essais) >= ESSAIS_MAX:
        raise securite.JetonInvalide("Trop d'essais : réessayez dans une minute.")
    _essais.append(t)
    entree = _codes.pop(code.strip(), None)           # usage unique : retiré dès le premier essai
    if entree is None or entree[1] < t:
        raise securite.JetonInvalide("Code de liaison invalide ou expiré.")
    liens = _charger()
    liens[str(telegram_id)] = entree[0]
    _sauver(liens)
    return entree[0]


def utilisateur_pour(telegram_id: int) -> str | None:
    user = _charger().get(str(telegram_id))
    return user if user in securite.liste_utilisateurs() else None


def delier(telegram_id: int) -> None:
    liens = _charger()
    liens.pop(str(telegram_id), None)
    _sauver(liens)
