"""Étape 4 – API FastAPI : authentification, rôles, brouillons de tickets, approbation humaine.

Lancement :   uvicorn api.main:app --port 8080       (documentation interactive : http://127.0.0.1:8080/docs)
Toutes les routes (sauf /health et /auth/login) exigent un jeton de session : Authorization: Bearer <jeton>.
Les droits sont vérifiés CÔTÉ SERVEUR à chaque appel (sav/securite.py). L'IA ne crée jamais de ticket.
"""
import hmac
import os
import time
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from sav import comptes, securite, telegram_liens
from sav import maintenance as MT

load_dotenv()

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


def cle_service(x_service_key: str | None = Header(default=None)) -> None:
    """Clé partagée avec le bot (variable d'environnement BOT_SERVICE_KEY). Sans clé configurée : routes désactivées."""
    attendue = os.getenv("BOT_SERVICE_KEY", "")
    if not attendue:
        raise HTTPException(503, "Liaison de messagerie non configurée (BOT_SERVICE_KEY manquante).")
    if not x_service_key or not hmac.compare_digest(x_service_key, attendue):
        raise HTTPException(401, "Clé de service invalide.")


async def get_asker():
    """Orchestrateur SAV (LangGraph + MCP + Ollama), chargé à la demande. Surchargé dans les tests."""
    from sav.orchestrateur import ask
    return ask


# Limite d'appels coûteux (/ask) : 10 par minute et par utilisateur
ASK_MAX, ASK_FENETRE_S = 10, 60
_appels_ask: dict[str, list[float]] = {}


# ------------------------------------------------------------------ modèles
class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class BrouillonIn(BaseModel):
    equipment_id: str = Field(pattern=r"^SN-\d+$", description="Numéro de série, ex. SN-1001")
    description: str = Field(min_length=5, max_length=1000)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    image_b64: str | None = Field(default=None, max_length=7_000_000, description="Photo en base64 (facultatif)")


class LienIn(BaseModel):
    code: str = Field(max_length=16)
    telegram_id: int


class SessionIn(BaseModel):
    telegram_id: int


class Corrections(BaseModel):
    """Corrections humaines : seules les valeurs connues du classifieur sont acceptées."""
    categorie: Literal["developpement", "bug", "reunion", "redaction", "analyse_donnees",
                       "administratif", "support_client", "autre"] | None = None
    priorite: Literal["haute", "moyenne", "basse"] | None = None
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


# ------------------------------------------------------------------ assistant SAV
@app.post("/ask")
async def poser_question(body: AskIn, user: str = Depends(exiger("lire")), asker=Depends(get_asker)):
    """Question au SAV agentique (RAG multimodal + garantie + historique). Ne peut jamais créer de ticket."""
    maintenant = time.time()
    recents = [t for t in _appels_ask.get(user, []) if maintenant - t < ASK_FENETRE_S]
    if len(recents) >= ASK_MAX:
        raise HTTPException(429, "Trop de questions : réessayez dans une minute.")
    _appels_ask[user] = recents + [maintenant]
    chemin = None
    if body.image_b64:
        import base64
        import pathlib
        import tempfile
        try:
            octets = base64.b64decode(body.image_b64, validate=True)
        except Exception:
            raise HTTPException(422, "Image invalide (base64 attendu).")
        if not (octets.startswith(b"\xff\xd8") or octets.startswith(b"\x89PNG")):
            raise HTTPException(422, "Seuls les formats JPEG et PNG sont acceptés.")
        fichier = pathlib.Path(tempfile.gettempdir()) / f"sav_{user}_{int(maintenant)}.img"
        fichier.write_bytes(octets)
        chemin = str(fichier)
    try:
        res = await asker(body.question, chemin)
    except Exception as e:  # Ollama ou serveur MCP indisponible
        raise HTTPException(503, f"Assistant indisponible : {type(e).__name__}. Vérifiez Ollama et le serveur MCP.")
    return {"answer": res.get("final", ""), "routing": {"depanneur": res.get("need_depanneur"),
                                                        "garantie": res.get("need_garantie")}}


# ------------------------------------------------------------------ liaison Telegram
@app.post("/telegram/link-code")
def code_de_liaison(user: str = Depends(utilisateur_courant)):
    """L'utilisateur connecté obtient un code à usage unique (10 min) à envoyer au bot : /start CODE."""
    return {"code": telegram_liens.creer_code(user), "valide_secondes": telegram_liens.DUREE_CODE}


@app.post("/telegram/link", dependencies=[Depends(cle_service)])
def lier_telegram(body: LienIn):
    try:
        return {"username": telegram_liens.lier(body.code, body.telegram_id)}
    except securite.JetonInvalide as e:
        raise HTTPException(400, str(e))


@app.post("/telegram/session", dependencies=[Depends(cle_service)])
def session_telegram(body: SessionIn):
    """Le bot obtient une session pour le compte lié : les droits sont ceux de l'utilisateur, vérifiés côté serveur."""
    user = telegram_liens.utilisateur_pour(body.telegram_id)
    if user is None:
        raise HTTPException(404, "Compte Telegram non lié.")
    return {"access_token": securite.creer_session(user), "username": user}
