"""Étape 4 – Logique des commandes du bot (indépendante de Telegram, donc testable).

Chaque commande appelle l'API FastAPI avec la session du compte lié : les droits sont vérifiés CÔTÉ SERVEUR.
Le bot ne contient aucune règle d'autorisation et ne peut rien faire que l'API refuserait.
"""
AIDE = (
    "Commandes :\n"
    "/start CODE : lier ce compte Telegram à votre compte (code obtenu via l'API : POST /telegram/link-code)\n"
    "/ask question : poser une question au SAV (documentation, garantie, historique)\n"
    "/analyze : envoyer une photo avec la légende /analyze (+ votre question)\n"
    "/history SN-1001 : historique des interventions\n"
    "/tickets [SN-1001] : tickets ouverts (ou tous les tickets)\n"
    "/create_ticket SN-1001 description : préparer un BROUILLON de ticket\n"
    "/approve T-0001 : approuver un brouillon (technicien) -> le ticket est créé\n"
    "/cancel T-0001 : annuler un brouillon (technicien)"
)
NON_LIE = ("Ce compte Telegram n'est pas lié. Connectez-vous à l'API, appelez POST /telegram/link-code, "
           "puis envoyez ici : /start CODE")


class ApiClient:
    """Petit client HTTP de l'API (http = httpx.Client ou fastapi.testclient.TestClient)."""

    def __init__(self, http, cle_service: str):
        self.http, self.cle = http, cle_service

    def lier(self, code, telegram_id):
        return self.http.post("/telegram/link", json={"code": code, "telegram_id": telegram_id},
                              headers={"X-Service-Key": self.cle})

    def session(self, telegram_id):
        return self.http.post("/telegram/session", json={"telegram_id": telegram_id},
                              headers={"X-Service-Key": self.cle})

    def appel(self, methode, chemin, jeton, **kw):
        return self.http.request(methode, chemin, headers={"Authorization": f"Bearer {jeton}"}, **kw)


def _erreur(r) -> str:
    try:
        detail = r.json().get("detail", "")
    except Exception:
        detail = ""
    if isinstance(detail, list):
        detail = "paramètres invalides"
    return {401: "🔒 Session invalide", 403: "⛔ Action refusée", 404: "❓ Introuvable", 409: "⚠️ Conflit",
            422: "⚠️ Entrée invalide", 429: "⏳ Trop de demandes", 503: "🔌 Service indisponible"
            }.get(r.status_code, f"Erreur {r.status_code}") + (f" : {detail}" if detail else "")


def _ticket(t: dict) -> str:
    return (f"{t['id']} · {t['equipment_id']} · {t['statut']}\n"
            f"   {t['categorie']} / {t['priorite']} / bloquant={t['bloquant']}\n   {t['title']}")


def traiter(api: ApiClient, commande: str, args: str, telegram_id: int, image_b64: str | None = None) -> str:
    """Exécute une commande et renvoie le texte de la réponse."""
    args = (args or "").strip()
    if commande == "help":
        return AIDE
    if commande == "start":
        if not args:
            return "Bienvenue sur MaintiDoc SAV.\n\n" + AIDE
        r = api.lier(args, telegram_id)
        return f"✅ Compte lié à « {r.json()['username']} »." if r.status_code == 200 else _erreur(r)

    s = api.session(telegram_id)                      # sans compte lié : aucune action possible
    if s.status_code == 404:
        return NON_LIE
    if s.status_code != 200:
        return _erreur(s)
    jeton = s.json()["access_token"]

    if commande in ("ask", "analyze"):
        if commande == "analyze" and not image_b64:
            return "Envoyez une photo avec la légende « /analyze votre question »."
        if len(args) < 3:
            return "Usage : /ask votre question"
        r = api.appel("POST", "/ask", jeton, json={"question": args, "image_b64": image_b64})
        return r.json()["answer"] if r.status_code == 200 else _erreur(r)
    if commande == "history":
        if not args:
            return "Usage : /history SN-1001"
        r = api.appel("GET", f"/equipment/{args.split()[0]}/history", jeton)
        if r.status_code != 200:
            return _erreur(r)
        return "\n".join(f"{i['date']} · {i['type']} · {i['description']}" for i in r.json()) or "Aucune intervention."
    if commande == "tickets":
        r = api.appel("GET", f"/equipment/{args.split()[0]}/tickets" if args else "/tickets", jeton)
        if r.status_code != 200:
            return _erreur(r)
        return "\n".join(_ticket(t) for t in r.json()) or "Aucun ticket."
    if commande == "create_ticket":
        sn, _, description = args.partition(" ")
        if not sn or not description.strip():
            return "Usage : /create_ticket SN-1001 description du problème"
        r = api.appel("POST", "/tickets/draft", jeton, json={"equipment_id": sn.upper(), "description": description.strip()})
        if r.status_code != 201:
            return _erreur(r)
        t = r.json()
        if t["statut"] == "ouvert":
            return f"Ticket déjà OUVERT :\n{_ticket(t)}\nAucun nouveau brouillon créé."
        return f"📝 Brouillon préparé (pas encore créé) :\n{_ticket(t)}\nUn technicien doit l'approuver : /approve {t['id']}"
    if commande in ("approve", "cancel"):
        if not args:
            return f"Usage : /{commande} T-0001"
        r = api.appel("POST", f"/tickets/{args.split()[0].upper()}/{commande}", jeton)
        if r.status_code != 200:
            return _erreur(r)
        return ("✅ Ticket créé :\n" if commande == "approve" else "🚫 Brouillon annulé :\n") + _ticket(r.json())
    return "Commande inconnue.\n\n" + AIDE
