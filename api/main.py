"""Étape 4 – API FastAPI : authentification, rôles, brouillons de tickets, approbation humaine.

Lancement :   uvicorn api.main:app --port 8080       (documentation interactive : http://127.0.0.1:8080/docs)
Toutes les routes (sauf /health et /auth/login) exigent un jeton de session : Authorization: Bearer <jeton>.
Les droits sont vérifiés CÔTÉ SERVEUR à chaque appel (sav/securite.py). L'IA ne crée jamais de ticket.
"""
import time

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from sav import comptes, securite
from sav import maintenance as MT

app = FastAPI(title="MaintiDoc SAV API", version="0.1")
bearer = HTTPBearer(auto_error=False)

# Anti force brute : 5 échecs par compte -> blocage de 60 s (en mémoire)
ECHECS_MAX, BLOCAGE_S = 5, 60
_echecs: dict[str, list[float]] = {}


# ------------------------------------------------------------------ dépendances
def utilisateur_courant(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if creds is None:
        raise HTTPException(401, "Authentification requise.")
    try:
        return securite.verifier_session(creds.credentials)
    except securite.JetonInvalide as e:
        raise HTTPException(401, str(e))


def exiger(action: str):
    """Dépendance : l'utilisateur connecté doit avoir le droit `action` (revérifié côté serveur)."""
    def verif(user: str = Depends(utilisateur_courant)) -> str:
        try:
            securite.verifier_permission(user, action)
        except securite.AccesRefuse as e:
            raise HTTPException(403, str(e))
        return user
    return verif


def get_classeur():
    """Classifieur de tickets (modèle LoRA). Surchargé dans les tests ; chargé à la demande en production."""
    from sav.ticket_classifier import classer
    return classer


# ------------------------------------------------------------------ modèles
class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class BrouillonIn(BaseModel):
    equipment_id: str = Field(pattern=r"^SN-\d+$", description="Numéro de série, ex. SN-1001")
    description: str = Field(min_length=5, max_length=1000)


class Corrections(BaseModel):
    categorie: str | None = None
    priorite: str | None = None
    bloquant: bool | None = None


# ------------------------------------------------------------------ routes
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/auth/login")
def login(body: Login):
    maintenant = time.time()
    recents = [t for t in _echecs.get(body.username, []) if maintenant - t < BLOCAGE_S]
    if len(recents) >= ECHECS_MAX:
        raise HTTPException(429, "Trop de tentatives : réessayez dans une minute.")
    if not comptes.authentifier(body.username, body.password):
        _echecs[body.username] = recents + [maintenant]
        raise HTTPException(401, "Identifiants invalides.")
    _echecs.pop(body.username, None)
    return {"access_token": securite.creer_session(body.username), "token_type": "bearer"}


@app.get("/me")
def me(user: str = Depends(utilisateur_courant)):
    role = securite.liste_utilisateurs()[user]
    return {"username": user, "role": role, "permissions": sorted(securite.PERMISSIONS[role])}


@app.get("/equipment/{equipment_id}/history")
def historique(equipment_id: str, user: str = Depends(exiger("lire"))):
    return MT.get_equipment_history(equipment_id)


@app.get("/equipment/{equipment_id}/tickets")
def tickets_ouverts(equipment_id: str, user: str = Depends(exiger("lire"))):
    return MT.get_open_tickets(equipment_id)


@app.get("/tickets")
def tickets(statut: str | None = None, user: str = Depends(exiger("lire"))):
    return MT.lister_tickets(statut)


@app.post("/tickets/draft", status_code=201)
def brouillon(body: BrouillonIn, user: str = Depends(exiger("brouillon")), classer=Depends(get_classeur)):
    t = MT.preparer_ticket(body.equipment_id, body.description, classer=classer)
    if "erreur" in t:
        raise HTTPException(404, t["erreur"])
    return t


def _decision(resultat):
    if resultat is None:
        raise HTTPException(409, "Brouillon introuvable ou déjà traité.")
    return resultat


@app.post("/tickets/{ticket_id}/approve")
def approuver(ticket_id: str, corrections: Corrections | None = None, user: str = Depends(exiger("approuver"))):
    """Approbation humaine : génère le jeton signé puis crée le ticket (create_ticket vérifie tout côté serveur)."""
    try:
        c = corrections.model_dump(exclude_none=True) if corrections else None
        return _decision(MT.approuver_et_creer(ticket_id, user, c))
    except (securite.AccesRefuse, securite.JetonInvalide) as e:
        raise HTTPException(403, str(e))


@app.post("/tickets/{ticket_id}/refuse")
def refuser(ticket_id: str, user: str = Depends(exiger("annuler"))):
    return _decision(MT.refuser_brouillon(ticket_id, user))


@app.post("/tickets/{ticket_id}/cancel")
def annuler(ticket_id: str, user: str = Depends(exiger("annuler"))):
    return _decision(MT.annuler_brouillon(ticket_id, user))
