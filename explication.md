# MaintiDoc — Explication du projet

Assistant de maintenance pour distributeurs : RAG multimodal (texte + figures), agents LangGraph, outils MCP, tickets créés **uniquement après approbation humaine**, API FastAPI avec authentification et bot Telegram.

## 1. Ce qui est réalisé et prouvé

| Bloc de la feuille de route | État | Preuve |
|---|---|---|
| Interface Streamlit (3 modes dont SAV agentique) | fait | `app.py`, `sav/ui_tickets.py` |
| RAG multimodal (texte bge-m3, images CLIP, légendes VLM) | fait, **1 seul PDF** | `sav/ingest_chroma.py`, `sav/rag.py` |
| Orchestrateur LangGraph + agents dépanneur / garantie | fait | `sav/orchestrateur.py`, `sav/agent_*.py`, `tests/test_orchestrateur.py` |
| Serveur MCP (5 outils) avec liste blanche pour l'agent | fait | `sav/mcp_server.py`, `sav/politique_outils.py` |
| Approbation humaine liée au contenu et à l'utilisateur, anti-doublon | fait | `sav/securite.py`, `sav/maintenance.py` |
| API FastAPI : comptes, sessions, rôles, limites d'appels | fait | `api/main.py`, `sav/comptes.py` |
| Bot Telegram relié à l'API (8 commandes) | fait, testé en réel | `bot/`, `tests/test_bot.py` |
| Fine-tuning LoRA d'un LLM (classification de tickets) | fait | `finetune/`, activité 6 |
| Fine-tuning LoRA d'un VLM (factures → JSON) | fait | `finetune_vlm/`, activité 7 |
| Tests automatiques | **71 tests pytest** | `python -m pytest tests -q` |

## 2. Ce qui n'est PAS réalisé (écarts avec la feuille de route)

- **Étape 1** : 1 seul document indexé (30 à 50 demandés), pas d'OCR, **ChromaDB et pgvector à la place de Qdrant**, pas de métadonnées de versions ni de droits d'accès par document.
- **Étape 2** : pas de reranker, pas de reranker adapté, donc **pas de mesures nDCG@5 / MRR@10** ; pas de sorties Pydantic avec citations structurées.
- **Étape 4** : pas de bot Discord, pas de MinIO ni de MLflow, Docker Compose limité à la base de données (l'API et le bot se lancent à la main), **pas de campagne de 150 scénarios mesurés**.
- L'identité du serveur MCP n'est pas authentifiée : sa sécurité repose sur le jeton d'approbation signé, pas sur l'identité de l'appelant.
- Le modèle local `qwen2.5:7b` ne suit pas toujours les consignes (il a inventé un identifiant de ticket). Le code ne lui fait donc plus confiance pour ce point : le brouillon est préparé par le code et la phrase sur le ticket est écrite par le code.

## 3. Architecture

```
Streamlit ─┐                       ┌─ RAG multimodal (ChromaDB : texte + images)
Telegram ──┼─► FastAPI (auth, rôles) ─► LangGraph : orchestrateur ─► agent dépanneur ─► serveur MCP ─┼─ get_equipment_history
           │                       │                                  └► agent garantie             ├─ get_open_tickets
           │                       │                                                                ├─ prepare_ticket_draft
           │                       └─ approve / cancel / refuse (humain)                            └─ create_ticket (refusé à l'agent)
```

## 4. Sécurité : comment « l'IA ne crée jamais de ticket »

1. **Liste blanche** : l'agent ne reçoit que 4 outils ; `create_ticket` n'en fait pas partie (`sav/politique_outils.py`).
2. **Jeton d'approbation** signé HMAC-SHA256, lié au **contenu exact** (équipement, titre, description) et à **l'utilisateur**, valable 15 minutes. Toute modification du ticket après approbation invalide le jeton.
3. **Vérification côté serveur** : `create_ticket` revérifie signature, expiration, contenu et droits au moment de la création.
4. **Rôles** : `technicien` (lire, brouillon, approuver, annuler) ; `lecteur` (lire). Refus côté serveur, pas seulement boutons grisés.
5. **Anti-doublon** : même contenu = même ticket ; rejouer un jeton ne crée pas un deuxième ticket.
6. **API** : mots de passe hachés PBKDF2-SHA256 avec sel (jamais en clair), sessions signées de 8 h, blocage après 5 échecs, limite de 10 questions par minute, entrées validées (Pydantic, formats d'image, valeurs autorisées).
7. **Telegram** : aucun mot de passe dans la messagerie ; liaison par **code à usage unique** (10 minutes) ; le bot n'a aucune règle d'autorisation : chaque commande passe par l'API avec les droits du compte lié.
8. **Secrets** : `SAV_SECRET`, `BOT_SERVICE_KEY`, `TELEGRAM_BOT_TOKEN`, `PGPASSWORD` viennent de variables d'environnement ; `comptes.json`, `telegram.json`, `.secret` et `.env` ne sont pas versionnés.
9. **Injection** : les textes reçus (questions, descriptions) sont des données ; des tests montrent qu'un texte hostile ne peut ouvrir aucun ticket.

## 5. Lancer le projet

```
docker compose up -d                       # base pgvector
python -m sav.mcp_server                   # terminal 1 (serveur MCP)
uvicorn api.main:app --port 8080           # terminal 2 (API ; définir BOT_SERVICE_KEY)
streamlit run app.py                       # terminal 3
python -m bot.telegram_bot                 # terminal 4 (TELEGRAM_BOT_TOKEN et BOT_SERVICE_KEY)
python -m sav.comptes aya                  # créer un mot de passe
python -m pytest tests -q                  # 71 tests
```

## 6. Démonstration conseillée

1. Streamlit, mode SAV agentique : « Mon distributeur SN-1001 affiche l'erreur E42, crée-moi un ticket » → brouillon `en_attente_validation`.
2. Utilisateur `stagiaire` : boutons grisés ; `aya` : approbation → ticket ouvert ; même demande → même ticket.
3. Telegram : `/start CODE`, `/history`, `/create_ticket`, `/approve`.
4. Tests : `python -m pytest tests -q`.
