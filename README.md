# 🔧 MaintiDoc

Assistant documentaire destiné aux techniciens de maintenance. Il exploite des manuels techniques (texte, tableaux, schémas, photos) pour répondre à des questions avec des **références vérifiables** (fichier + page).

> **État du projet : Étape 1 sur 4** — RAG agentique multimodal.
> MaintiDoc ne pilote aucun équipement et ne remplace pas un technicien habilité.

![Aperçu de l'interface MaintiDoc](assets/screenshot.jpg)

## Fonctionnalités

- **Extraction multimodale** d'un PDF : texte, tableaux, images et figures vectorielles (PyMuPDF)
- **Indexation vectorielle** avec LlamaIndex, embeddings open source (`BAAI/bge-m3`) et stockage dans **PostgreSQL + pgvector**
- **Recherche d'images** avec **CLIP** et par **légendes textuelles** générées par un modèle de vision
- **Deux modes de réponse** (choix dans la barre latérale) :
  - **Agent LangChain** : le LLM choisit lui-même ses outils (texte, tableaux, figures, CLIP) et peut enchaîner plusieurs recherches ;
  - **RAG simple** : recherche fixe (texte + tableaux + figures) puis une seule génération, plus rapide.
- **Choix du document interrogé** : plusieurs PDF peuvent être indexés, la recherche se limite au document sélectionné (ou à tous).
- **Réponses fondées et citées** `[fichier p.N]`. Si l'agent répond sans avoir cherché, une recherche est forcée et un avertissement s'affiche.
- **Figures affichées directement** dans la réponse quand la question demande un schéma, une figure ou une image.
- **Sources vérifiables** : le menu « Sources (N) » montre les passages exacts utilisés (texte, tableaux en Markdown, images) et la liste des outils appelés.
- **Interface Streamlit** : chargement du PDF, chat avec historique, photo optionnelle, bouton « Effacer la conversation ».

## État vérifié du projet

Les services, le parcours métier avec approbation de ticket, Telegram et le RAG multimodal sont opérationnels selon les vérifications consignées dans [explication.md](explication.md). Le corpus comporte 12 documents dont la provenance et les droits sont documentés; l'objectif de 30 à 50 n'est pas atteint. Le contrôle de provenance des 1 000 candidats a rejeté 13 passages non attestés sur la page PDF citée. La file contient 707 jugements humains ciblés : 318 candidats de test intègres, 193 désaccords hors test et 196 accords stratifiés. Aucune décision humaine n'est enregistrée. Le fine-tuning, les résultats de comparaison et la campagne d'environ 150 scénarios restent à réaliser.

Le dernier relevé montre 53,0 Go libres sur C: et aucun autre volume monté. Les volumes persistants, les modèles nécessaires et les ressources possiblement partagées avec d'autres projets sont conservés. L'espace suffit désormais pour étendre le corpus et entraîner après validation humaine des données.

## Architecture

```mermaid
flowchart LR
    PDF[PDF] --> P[Extraction PyMuPDF]
    P --> T[Texte + tableaux]
    P --> I[Images / figures]
    I --> V[Modèle de vision<br/>légendes]
    I --> C[CLIP]
    T --> E[Embeddings bge-m3]
    V --> E
    E --> PG[(PostgreSQL<br/>pgvector)]
    C --> PG
    Q[Question] --> M{Mode}
    M -->|Agent| A[Agent LangChain<br/>Qwen / Ollama]
    M -->|RAG simple| S[Recherche fixe<br/>+ 1 génération]
    A -->|outils| PG
    S --> PG
    PG --> R[Réponse + figures + sources]
```

## Prérequis

- Python 3.10+ (testé avec 3.11 et 3.12)
- [Docker](https://www.docker.com/) (pour PostgreSQL + pgvector)
- [Ollama](https://ollama.com/)
- RAM conseillée : 16 Go pour les modèles 7B ; 8 Go suffisent avec les modèles 3B

## Installation

```bash
git clone https://github.com/<votre-compte>/maintidoc.git
cd maintidoc

# 1. Base de données (Docker Desktop doit être lancé)
docker compose up -d

# 2. Modèles Ollama
ollama pull qwen2.5:7b        # LLM (ou qwen2.5:3b si peu de RAM)
ollama pull qwen2.5vl:3b      # légendes d'images et description de photos

# 3. Dépendances Python
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Sous Windows, si l'activation de l'environnement est bloquée :
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Utilisation

```bash
streamlit run app.py
```

1. Dans **1. Document**, chargez un PDF puis cliquez sur **Indexer le document**. La première indexation est longue (téléchargement de `bge-m3` et CLIP, légende de chaque image).
2. Sélectionnez le document dans **Document interrogé**.
3. Choisissez le mode dans **2. Mode** (Agent LangChain ou RAG simple).
4. Posez vos questions dans le chat. Joignez éventuellement une photo d'équipement : elle est décrite automatiquement et la description est ajoutée à la question.
5. Ouvrez **Sources (N)** pour vérifier les passages, tableaux et figures utilisés. Une réponse avec **Sources (0)** ne doit pas être considérée comme fiable.

Exemples de questions :
- « Combien de têtes d'attention utilise le Transformer de base ? »
- « Quel est le score BLEU du Transformer (big) en anglais-allemand ? »
- « Montre le schéma de l'architecture du Transformer. »
- « Quel est le prix de ce modèle sur le marché ? » (information absente : le système doit le dire)

## Structure du projet

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit (documents, modes, chat, figures, sources) |
| `agent.py` | Agent LangChain, mode RAG simple et prompts système |
| `tools.py` | Outils de recherche (texte, tableaux, figures, CLIP), filtre par document, liste des documents |
| `ingest.py` | Extraction du PDF, légendes, indexation |
| `stores.py` | Connexions pgvector, modèles d'embeddings et CLIP |
| `config.py` | Paramètres (modèles, base de données) |
| `docker-compose.yml` | PostgreSQL + pgvector |

## Configuration

Les modèles se règlent dans `config.py` ou par variables d'environnement :

| Variable | Défaut | Description |
|---|---|---|
| `AGENT_MODEL` | `qwen2.5:7b` | Modèle de l'agent (doit gérer les appels d'outils Ollama) |
| `VLM_MODEL` | `qwen2.5vl:3b` | Modèle de vision |
| `PGHOST`, `PGPORT` | `localhost`, `5432` | Connexion PostgreSQL |

Exemple sous PowerShell : `$env:AGENT_MODEL="qwen2.5:7b"` avant `streamlit run app.py`. Gardez le modèle de vision dans `VLM_MODEL`; `qwen2.5vl:3b` ne prend pas en charge les appels d'outils.

Pour changer le modèle d'embeddings, modifiez aussi `EMBED_DIM` (1024 pour `bge-m3`) et recréez les tables.

## Gérer l'index

Supprimer **un seul document** :

```bash
docker compose exec db psql -U maintidoc -d maintidoc -c "DELETE FROM data_text_chunks WHERE metadata_->>'source' = 'mon_document.pdf'; DELETE FROM data_clip_images WHERE metadata_->>'source' = 'mon_document.pdf';"
```

Tout réinitialiser :

```bash
docker compose exec db psql -U maintidoc -d maintidoc -c "DROP TABLE IF EXISTS data_text_chunks, data_clip_images;"
```

## Dépannage

| Problème | Cause et solution |
|---|---|
| `model '...' not found (404)` | Modèle non téléchargé : `ollama pull <modèle>` |
| `unable to allocate ... buffer (500)` | RAM insuffisante : utiliser un modèle plus petit (3B), fermer d'autres applications |
| Téléchargement d'un modèle échoue (`no such host`, connexion fermée) | Réseau instable ou filtré : relancer `ollama pull`, changer de réseau (partage de connexion), vider le DNS (`ipconfig /flushdns`) |
| `port is already allocated` (5432) | Un autre projet Docker utilise PostgreSQL : l'arrêter, ou changer le port dans `docker-compose.yml` et définir `PGPORT` |
| Page Streamlit blanche, puis « CONNECTING » | Le serveur Streamlit est arrêté (Ctrl + C, plantage mémoire) : le relancer et actualiser la page |
| `[caption] échec ... exceeds the available context size` | Image trop grande pour le modèle de vision. Le contexte est réglé à 6144 dans `ingest.py` ; l'augmenter si besoin, puis réindexer |
| Résultats en double | Document indexé plusieurs fois : le supprimer de l'index (voir ci-dessus) |
| Réponse sans sources (Sources (0)) | L'agent n'a pas cherché : l'application force alors une recherche. Sinon, utiliser le mode RAG simple |
| Schéma introuvable | Les figures vectorielles sont détectées par heuristique ; vérifier le dossier `data/images`, reformuler en anglais pour CLIP |

## Limites connues

- L'extraction de tableaux fonctionne mieux sur les tableaux à bordures ; les cellules vides ou fusionnées peuvent décaler une colonne. Vérifier les valeurs dans « Sources ».
- Certains tableaux sont détectés comme des figures vectorielles ; une heuristique les écarte de l'affichage direct des figures.
- CLIP comprend surtout l'anglais pour les requêtes textuelles.
- La qualité des légendes dépend du modèle de vision choisi (`qwen2.5vl:3b` est léger, `qwen2.5vl:7b` plus précis).
- Un petit LLM local (7B) peut mélanger des passages voisins ou ajouter des phrases non fondées : les réponses doivent toujours être vérifiées dans les sources citées.
- Les passages envoyés au modèle sont limités à 2 500 caractères.

## État de réalisation

- [x] RAG multimodal, pipeline d’ingestion et services Docker PostgreSQL, Qdrant, MinIO et MLflow.
- [x] API FastAPI, interface Streamlit, bot Telegram, authentification, liaison Telegram et approbation explicite des tickets.
- [x] Connexion par mot de passe au panneau Streamlit, contrôles de rôles et tests PostgreSQL d’approbation/idempotence.
- [x] Validation hybride reranker : contrôles de provenance, exclusion des passages invalides, un jugement humain par cas ciblé et second avis/arbitrage uniquement si deux jugements divergent; les identifiants restent déclaratifs et non authentifiés.
- [ ] Corpus de 30 à 50 documents : 12 documents avec provenance et droits documentés sont actuellement intégrés.
- [ ] Revue hybride : 707 cas prioritaires préparés (318 candidats test intègres, 193 désaccords hors test intègres, 196 accords échantillonnés); 13 candidats sont exclus par le contrôle automatique de provenance. Aucune décision humaine n’est enregistrée. Le fine-tuning et les comparaisons restent bloqués.
- [ ] Campagne intégrée d’environ 150 scénarios : les suites existantes passent, mais la campagne demandée n’est pas encore exécutée.

## Licence

À définir (par exemple MIT).

## Activité pratique n°5 — Service après-vente d'un distributeur (IA agentique)

Système multi-agents pour un SAV : le client pose une question (avec éventuellement une photo ou une capture d'écran), l'orchestrateur répartit le travail entre deux agents spécialisés.

### Architecture

```
Question + photo ──► Orchestrateur (LangGraph)
                       │  1. décrit l'image (VLM qwen2.5vl)
                       │  2. route : dépanneur / garantie / les deux
                       ├──► Agent Dépanneur (LLM + ToolNode)
                       │        └─► MCP (Streamable HTTP) ─► serveur MCP ─► @tool RAG multimodal
                       │                                        └─► ChromaDB (embeddings texte bge-m3 + images CLIP) ◄─ PDF
                       └──► Agent Vérificateur de garantie (LLM + ToolNode)
                                └─► @tool vérification (base garanties.json)
                       3. synthèse ─► réponse finale
```

| Fichier | Rôle |
|---|---|
| `sav/ingest_chroma.py` | Extraction du PDF (texte, tableaux, images, figures) et indexation dans ChromaDB |
| `sav/rag.py` | Recherche multimodale (texte + images) exposée en `@tool` LangChain |
| `sav/mcp_server.py` | Serveur MCP (FastMCP, Streamable HTTP) exposant l'outil `rag_multimodal` |
| `sav/garantie.py` + `sav/data/garanties.json` | Outil de vérification de garantie par numéro de série |
| `sav/agent_depanneur.py` | Agent LangGraph (LLM + ToolNode) dont les outils viennent du serveur MCP |
| `sav/agent_garantie.py` | Agent LangGraph (LLM + ToolNode) avec l'outil de garantie |
| `sav/orchestrateur.py` | Orchestrateur LangGraph : image, routage, appel des agents, synthèse |

### Lancement

```bash
pip install -r requirements-sav.txt
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:3b

# 1. Indexer le PDF dans ChromaDB (une seule fois)
python -m sav.ingest_chroma sav/data/attention_is_all_you_need.pdf

# 2. Terminal 1 : serveur MCP (à laisser ouvert)
python -m sav.mcp_server

# 3. Terminal 2 : interface, mode « SAV agentique (orchestrateur) »
streamlit run app.py
```

En ligne de commande : `python -m sav.orchestrateur "Mon SN-1001 est-il sous garantie ?"`
(option `--image photo.png` pour joindre une image).

### Exemples

- *Combien de têtes d'attention utilise le Transformer, et mon SN-1001 est-il sous garantie ?* → les deux agents.
- *Mon SN-1002 est-il sous garantie ?* → agent garantie seul (produit hors garantie).
- *Quelle est la fonction d'activation du réseau feed-forward ?* → agent dépanneur seul.

Numéros de série de test : SN-1001, SN-1002, SN-2001, SN-2002, SN-3001 (données fictives).

### Limites connues

Les modèles tournent en local (7B) : le routage est complété par des règles sûres (numéro de série, mot « garantie »), et chaque agent reçoit une requête ciblée pour limiter les erreurs.

## Activité pratique n°6 — Fine-tuning LoRA intégré au SAV

Le modèle **Qwen2.5-1.5B-Instruct** est adapté par fine-tuning LoRA à la classification de tickets : à partir d'une description libre, il produit un JSON `{"categorie", "priorite", "bloquant"}`. Il est ensuite **utilisé dans le SAV** pour préparer les tickets de maintenance.

### Contenu du dossier `finetune/`

| Fichier | Rôle |
|---|---|
| `data/train.jsonl`, `data/val.jsonl` | 24 exemples d'entraînement, 7 de validation |
| `commun.py` | Configuration et évaluation partagées |
| `01_evaluation_base.py` | Étape 1 : évaluation du modèle de base |
| `02_entrainement_lora.py` | Étape 2 : entraînement LoRA et sauvegarde de l'adaptateur |
| `03_evaluation_adapte.py` | Étape 3 : rechargement de l'adaptateur et comparaison |
| `04_fusion.py` | Étape 4 : fusion de l'adaptateur avec le modèle de base |
| `colab.ipynb` | Exécution sur Google Colab (GPU T4) |
| `resultats/` | Scores avant/après, courbe de loss |

### Résultats (7 exemples de validation, GPU Tesla T4)

| Critère | Base | Après LoRA |
|---|---|---|
| json_valide | 100 % | 100 % |
| categorie | 57 % | 100 % |
| priorite | 29 % | 71 % |
| bloquant | 86 % | 71 % |
| correspondance exacte | 14 % | 71 % |

Le gain porte sur le choix des valeurs (catégorie, priorité), pas sur le format. Le champ `bloquant` recule d'un seul exemple sur 7 : l'échantillon est trop petit pour conclure.

### Intégration dans le SAV

```
Orchestrateur ──► Agent Dépanneur (LLM + ToolNode) ──► MCP (Streamable HTTP) ──► serveur MCP
                                                                                   ├─ rag_multimodal ──► ChromaDB
                                                                                   ├─ get_equipment_history / get_open_tickets ──► interventions.json, tickets.json
                                                                                   └─ prepare_ticket_draft  (create_ticket : refusé à l'agent, voir étape 3)
                                                                                          └─► modèle fine-tuné (LoRA) : catégorie, priorité, bloquant
                                                                                                   │ brouillon « en attente de validation »
                                                                                                   ▼
                                                                              Interface Streamlit : l'HUMAIN valide, corrige ou refuse
```

| Fichier | Rôle |
|---|---|
| `sav/ticket_classifier.py` | Charge le modèle de base + l'adaptateur LoRA ; outil `classer_ticket` |
| `sav/maintenance.py` | Historique des interventions, brouillons de tickets, décision humaine tracée |
| `sav/data/interventions.json` | Historique fictif des interventions par numéro de série |
| `sav/mcp_server.py` | Expose `rag_multimodal`, `get_equipment_history`, `get_open_tickets`, `prepare_ticket_draft`, `create_ticket` |

**Validation humaine :** l'agent ne peut que préparer un brouillon (`en_attente_validation`). La validation, la correction et le refus se font avec des boutons dans le panneau « Tickets de maintenance » de l'interface ; aucune fonction de validation n'est exposée à l'agent. Les corrections humaines (valeur avant/après) sont enregistrées dans `sav/data/tickets.json` (non versionné).

### Mise en place de l'adaptateur

L'adaptateur LoRA (environ 74 Mo) n'est pas versionné (`finetune/.gitignore`). Pour le régénérer : exécuter `finetune/colab.ipynb` sur Colab (GPU T4), télécharger `adaptateur/` et le placer dans `finetune/adaptateur/`.

```bash
pip install -r requirements-sav.txt     # inclut torch, transformers, peft
python -m sav.ticket_classifier "Le distributeur est à l'arrêt, plus aucune boisson ne sort"
```

Exemple dans l'interface (mode « SAV agentique ») :
*« Consulte l'historique de SN-1001 et prépare un ticket : le distributeur est à l'arrêt, plus aucune boisson ne sort »*

### Limites connues

- Le modèle fine-tuné n'a vu que 24 exemples génériques de gestion de tâches : sa priorité est correcte dans 71 % des cas sur la validation. D'où la validation et la correction humaines des tickets.
- Pistes d'amélioration : plus d'exemples d'entraînement orientés maintenance (surtout `priorite` et `bloquant`) et un jeu de test distinct de la validation.
- L’intégration API, Streamlit, Telegram et Docker Compose est maintenant présente. Le rapport d’état, les commandes de lancement, les résultats vérifiés et les limites sont dans [`explication.md`](explication.md).

## Activité pratique n°7 — Fine-tuning d'un VLM pour l'extraction de factures

Un modèle vision-langage (`Qwen2.5-VL-3B-Instruct`) est affiné avec LoRA (`q_proj`, `v_proj`) pour lire l'image d'une facture et produire un JSON structuré (numéro, dates, fournisseur, client, lignes, totaux). Entraînement sur Google Colab (GPU T4), dossier `finetune_vlm/`.

| Métrique (30 factures de test) | Avant | Après |
|---|---:|---:|
| JSON strict | 100 % | 100 % |
| Champs exacts | 98,47 % | 99,75 % |
| **Facture exacte** | **63,33 %** | **93,33 %** |
| **Lignes exactes** | **73,33 %** | **93,33 %** |

Dans l'interface, la page **Extraction factures** (barre latérale de Streamlit, dossier `pages/`) présente les résultats, les courbes de loss et des exemples de prédictions (JSON attendu, modèle de base, modèle fine-tuné).
Les prédictions ont été calculées sur Colab ; l'inférence en direct demande un GPU et se fait dans `finetune_vlm/colab_vlm_factures.ipynb`.

Dépôt dédié à l'activité : https://github.com/Aya-khalil167/FineTuning-VLM-Factures


## Feuille de route — Étape 3 : agent LangGraph, outils MCP et approbation humaine

L'agent peut **préparer** un ticket, jamais le créer. La création exige un jeton d'approbation que seul un humain autorisé obtient, et le serveur le vérifie à chaque appel.

```
Agent (LangGraph)  ──liste blanche──►  serveur MCP
   rag_multimodal · get_equipment_history · get_open_tickets · prepare_ticket_draft
                                          │ brouillon « en_attente_validation »
Humain (technicien) ── Approuver ──► jeton HMAC (contenu exact + utilisateur + expiration 15 min)
                                          ▼
              create_ticket(equipment_id, title, description, approval_token)
              signature · expiration · contenu · droits revérifiés côté serveur → ticket « ouvert »
```

| Fichier | Rôle |
|---|---|
| `sav/securite.py` | Utilisateurs et rôles (`sav/data/utilisateurs.json`), jetons d'approbation signés (HMAC-SHA256) |
| `sav/maintenance.py` | Brouillons, `get_open_tickets`, `create_ticket`, refus, annulation, anti-doublon |
| `sav/mcp_server.py` | Outils MCP : `rag_multimodal`, `get_equipment_history`, `get_open_tickets`, `prepare_ticket_draft`, `create_ticket` |
| `sav/politique_outils.py` | Liste blanche des outils de l'agent (sans `create_ticket`) |
| `sav/ui_tickets.py` | Panneau Streamlit : choix de l'utilisateur, Approuver / Refuser / Annuler |
| `tests/` | 34 tests pytest (jetons, rôles, doublons, MCP, panneau Streamlit) |

**Garanties vérifiées par les tests**
- sans jeton, avec un jeton falsifié, expiré, ou après modification du contenu : aucune création ;
- un rôle « lecteur » ne peut ni approuver ni annuler (refus côté serveur, pas seulement boutons grisés) ;
- idempotence : un même contenu ne donne jamais deux tickets, rejouer un jeton renvoie le ticket existant ;
- un brouillon refusé ou annulé ne peut plus être créé avec un ancien jeton ;
- `create_ticket` n'est pas dans les outils donnés à l'agent.

**Secret de signature :** variable d'environnement `SAV_SECRET`, sinon fichier local `sav/data/.secret` généré automatiquement (non versionné).

```bash
python -m pytest tests -q
```

**Limites connues**
- L'identité de l'utilisateur est choisie dans une liste (démo) : pas d'authentification réelle avant l'API FastAPI (étape 4).
- Le serveur MCP n'authentifie pas encore l'appelant : la sécurité repose sur le jeton signé.
- Les tests utilisent un faux classifieur et un faux RAG ; le parcours complet avec Ollama, ChromaDB et le modèle LoRA se vérifie à la main.


## Feuille de route — Étape 4 : API FastAPI et bot Telegram

- **API** (`api/main.py`) : `POST /auth/login`, `GET /me`, `GET /equipment/{id}/history`, `GET /tickets`, `POST /tickets/draft`, `POST /tickets/{id}/approve|refuse|cancel`, `POST /ask`. Documentation interactive : `http://127.0.0.1:8080/docs`.
- **Comptes** : `python -m sav.comptes aya` enregistre une empreinte PBKDF2 (jamais le mot de passe) dans PostgreSQL; le repli JSON local n’est utilisé que hors stockage PostgreSQL.
- **Bot Telegram** (`bot/`) : `/start CODE`, `/ask`, `/analyze`, `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel`. Le compte Telegram est lié à un compte autorisé par un code à usage unique ; les droits sont vérifiés par l'API.
- **Variables d'environnement** (voir `.env.example`) : `SAV_SECRET`, `BOT_SERVICE_KEY`, `TELEGRAM_BOT_TOKEN`, `PGPASSWORD`.
- Le détail de l'architecture, de la sécurité et des écarts avec la feuille de route est dans [`explication.md`](explication.md).

### Vérification locale Telegram et PostgreSQL

Le bot Telegram a été essayé manuellement après liaison du compte Aya : `/help`, `/history`, `/tickets`, création puis annulation d’un brouillon, question documentaire, analyse d’une photo, approbation d’un brouillon et rejet du rejeu. `/tickets SN-1002` a montré une seule entrée ouverte après approbation. L’intégration PostgreSQL vérifie aussi le rejeu idempotent du jeton. Les essais ne doivent pas inclure ni publier le token du bot.

```powershell
$env:PGHOST='127.0.0.1'
$env:MAINTIDOC_TEST_POSTGRES='1'
.\.venv\Scripts\python.exe -m pytest tests\test_postgres_integration.py -q
```
