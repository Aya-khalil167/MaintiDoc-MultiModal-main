# MAINTiDOC — état vérifié du projet

## Architecture réellement câblée

```mermaid
flowchart LR
    U[Technicien] --> UI[Streamlit]
    U --> TG[Telegram]
    UI --> API[FastAPI]
    TG --> API
    API --> LG[LangGraph]
    LG --> MC[Client MCP]
    MC --> MS[Serveur MCP]
    MS --> RAG[RAG hybride]
    RAG --> Q[Qdrant: BGE-M3 et CLIP]
    RAG --> S3[MinIO: PDF sources]
    API --> PG[PostgreSQL: équipements, utilisateurs, interventions, tickets]
    ML[MLflow] --> PG
    ML --> S3
```

`docker-compose.yml` définit PostgreSQL/pgvector, Qdrant, MinIO, MLflow et le profil `ingestion`. Les volumes de base de données, vecteurs, objets et modèles sont persistants; les services ont des healthchecks. Les ports de services sont liés à localhost. MLflow utilise PostgreSQL comme backend et MinIO comme stockage d'artefacts.

`sav/ingest_qdrant.py` contrôle chaque entrée du manifeste et son marqueur de droits, calcule SHA-256, copie le PDF dans MinIO, extrait texte/tableaux/figures, et déclenche Tesseract sur les pages presque vides. Le texte est découpé en blocs de 1 200 caractères avec chevauchement de 150. Les représentations BGE-M3 (1 024 dimensions) et CLIP (512 dimensions) sont enregistrées dans Qdrant. `sav/qdrant_rag.py` fusionne la recherche vectorielle, lexicale et visuelle par RRF. Les résultats de recherche gardent fichier, page, URL et hash pour les citations. `sav/rag.py` garde le repli Chroma pour les usages existants.

Pour le test local sur CPU, `sav/orchestrateur.py` route les demandes avec des règles légères, appelle explicitement les outils MCP autorisés et restitue les passages documentaires avec leurs citations. Cette voie évite le tool calling non pris en charge par `qwen2.5vl:3b` et garde la réponse technique liée au texte réellement récupéré. Les images sont réduites à 1 024 px avant analyse et la description VLM est limitée à 96 tokens; une demande d'analyse visuelle seule renvoie la description avant toute recherche documentaire. Les résultats RAG sont limités à deux extraits de 700 caractères. Le parcours texte a été exercé directement avec Qdrant et MCP; `qwen2.5:7b` dépassait le délai observé sur ce poste.

## Corpus et provenance

Le manifeste contient **12 documents** et les PDF sont sous `data/corpus/pdfs/`. Les sources vérifiées sont des publications officielles GovInfo, principalement des manuels historiques du gouvernement américain. Chaque ligne porte famille, équipement, version, source, marqueur et note de droits. Le nouveau manuel TM 5-4610-228-13 indique dans le PDF « approved for public release; distribution is unlimited ». Le TM 5-400 est accompagné sur sa notice GovInfo d'une déclaration explicite d'absence de copyright fédéral. Les sources historiques ne remplacent pas les instructions de fabricants applicables aux machines actuelles.

| Publication ajoutée durant cette phase | Famille | Source et droits |
|---|---|---|
| TM 5-4610-228-13, *Water Distribution System* (1986, changement 1991) | pompes | [Notice GovInfo](https://www.govinfo.gov/app/details/GOVPUB-D101-PURL-LPS36952), distribution unlimited dans le PDF |
| TM 5-400, *Engineer Maintenance Troops* (1945) | moteurs électriques et maintenance générale | [Notice GovInfo](https://www.govinfo.gov/app/details/GOVPUB-W-b2877e1e1b233d882cac4b0bc6dc9395), déclaration 17 USC 105 |

Les dix premières sources sont détaillées dans le manifeste et dans l'historique du projet. La cible de 30 à 50 documents **n'est pas atteinte**; seuls des documents à provenance et droits suffisamment établis sont retenus.

## Exécutions et résultats observés

- Les conteneurs PostgreSQL, Qdrant, MinIO et MLflow ont été lancés et déclarés `healthy`.
- Contrôle HTTP local du 2 janvier 2027 : Qdrant `/readyz`, MinIO `/minio/health/ready`, MLflow `/health`, FastAPI `/health` et Ollama `/api/tags` ont chacun répondu **200**. Les quatre conteneurs restent `healthy`.
- MLflow a créé une expérience, enregistré une métrique et un artefact dans MinIO lors d'un smoke test.
- Après ingestion des 12 documents, Qdrant comptait 3 754 points texte et 2 276 points image; MinIO contenait les 12 PDF. Le TM 5-4610-228-13 (178 pages) a créé 235 chunks, traité 15 pages par OCR et extrait 9 figures. Le TM 5-400 (76 pages) a créé 260 chunks, n'a nécessité aucun OCR et a extrait 12 figures.
- Une recherche Qdrant réelle sur le rembobinage des moteurs a renvoyé le TM 5-400 p. 58 avec sa source GovInfo, ainsi que des passages des manuels d'inspection p. 26 et de traitement des eaux usées p. 23. La fusion a aussi retourné une figure indexée; ces résultats restent des smoke tests, pas une évaluation de qualité statistique.
- PostgreSQL contient des équipements, comptes, historiques et tickets simulés identifiés comme tels, ainsi que les tickets historiques importés depuis les données locales. Le flux de brouillon, approbation explicite, création idempotente et annulation a été exercé contre PostgreSQL.
- Revalidation PostgreSQL du 2 janvier 2027 : `tests/test_postgres_integration.py` a réussi **2 tests** (`PGHOST=127.0.0.1`, `MAINTIDOC_TEST_POSTGRES=1`). Le test a préparé un ticket sur `MTR-SIM-001`, l’a approuvé comme `aya`, l’a créé, puis a rejoué le même jeton : le ticket existant a été renvoyé et aucun second ticket n’a été créé. Il a aussi vérifié l’annulation et le rejet du jeton annulé. Les données temporaires sont supprimées par le test.
- La suite disponible a été exécutée avec PostgreSQL activé après les dernières corrections : **86 tests réussis, 2 ignorés** (88 collectés). Elle couvre les routes API, rôles et permissions, bot, authentification et ticket Streamlit, arbitrage de validation, intégrité dataset et intégrations PostgreSQL. Cela ne constitue pas encore la campagne d'environ 150 scénarios demandée.

## Candidats de reranking et validation humaine

`finetune/finaliser_candidats_reranker.py` produit `finetune/data/reranker_1000_candidats.csv` à partir de passages documentaires indexés : 250 questions distinctes, quatre candidats par question (un passage source étiqueté positif automatiquement et trois négatifs proposés), 837 identifiants de passages distincts. Le validateur `finetune/valider_dataset_reranker.py` vérifie les pages, les sources, les empreintes, le contenu indexé, le nombre de candidats, les doublons intra-question et les fuites de document entre splits.

Dernier rapport d'intégrité automatique : 1 000/1 000 lignes contrôlées, zéro erreur, zéro validation humaine; les 1 000 jugements restent à examiner. Le calcul automatique a signalé 283 désaccords entre ses deux propositions. Les splits sont séparés par document et contiennent 134 questions train, 36 validation et 80 test. Ce contrôle confirme la cohérence de provenance; il **ne prouve pas** la pertinence des labels. `pages/2_Validation_reranker.py` permet les deux avis humains distincts, exporte un CSV reprenable et fournit un mode d'arbitrage par une troisième personne pour les désaccords. Les identifiants de validateurs saisis dans cette page ne sont pas authentifiés. Aucun jugement n'a été saisi dans ce dépôt. Aucun fine-tuning, score nDCG/MRR comparatif ni gain de reranker n'est revendiqué tant que les labels humains requis ne sont pas saisis.

## Système métier et garde-fou ticket

`sav/business_db.py` gère le schéma PostgreSQL et l'import idempotent des données existantes. Les fonctions métier dans `maintenance.py` utilisent PostgreSQL dans l'application; les fichiers JSON restent comme source de démonstration et repli de tests. Les données simulées portent une provenance de simulation. `sav/comptes.py` et `sav/securite.py` lisent les comptes et autorisations du stockage PostgreSQL. Le panneau Streamlit demande une authentification par mot de passe avant d'afficher les actions ticket; le rôle est revérifié côté serveur et un compte lecteur ne peut pas agir.

Le graphe et les outils métier peuvent préparer un brouillon. La création effective attend l'approbation humaine et un jeton de confirmation lié au contenu; les protections de concurrence/idempotence empêchent le rejeu de créer plusieurs tickets actifs. Le serveur MCP local a été exercé avec son client Streamable HTTP : les cinq outils ont été listés, puis `rag_multimodal` a retourné des passages Qdrant avec page et URL GovInfo.

### Vérification Telegram manuelle

Le compte Aya a été lié avec un code à usage unique. Le bot réel a répondu à `/help`, `/history SN-1001` et `/tickets SN-1001`. `/create_ticket SN-1002 ...` a produit le brouillon `T-0004`, puis `/cancel T-0004` l’a annulé. Lors d’un essai ultérieur, le bot a créé un ticket simulé sur `SN-1002` après `/approve`; `/tickets SN-1002` a montré une entrée ouverte avec la description « test approbation ». Le rejeu du même `/approve` a répondu « brouillon introuvable ou déjà traité » et aucun second ticket n’apparaît. Une demande documentaire a rendu des extraits avec références; une photo de pompe a rendu une description visuelle. Des essais antérieurs avec le modèle 7B ont expiré; le chemin local a ensuite été adapté à `qwen2.5vl:3b`, avec routage explicite des outils MCP, description d’image courte et récupération documentaire uniquement pour une question technique. Les numéros de série réels et les secrets ne sont pas consignés ici.

## Revue hybride et stockage (état du 2 janvier 2027)

Le contrôle automatique vérifie 1 000 lignes, 250 questions et 837 passages distincts; il ne certifie pas la pertinence. Les deux propositions automatiques concordent sur 717 lignes et divergent sur 283. Aucun avis humain n'est enregistré. Le plan déterministe `finetune/resultats/plan_validation_hybride.json` prépare 578 cas : les 320 exemples de test, 196 désaccords hors test et 62 accords échantillonnés dans les strates train/validation. Le test reste réservé à des jugements humains.

L'interface locale est `http://127.0.0.1:8501/2_Validation_reranker`. Charger `finetune/data/revue_humaine_prioritaire.csv`, choisir « Avis indépendant », saisir un identifiant distinct par personne et enregistrer les jugements. Télécharger puis recharger le CSV pour reprendre. Les désaccords entre personnes exigent un troisième identifiant dans « Arbitrer un désaccord ». Les identifiants sont déclaratifs, pas authentifiés. Aucune décision humaine n'est préremplie.

`finetune/fusionner_revue_hybride.py` sépare labels automatiques et humains. Un accord automatique hors test devient admissible seulement après revue de tous les cas de sa strate échantillonnée et si au moins 90 % des avis humains de cette strate concordent avec la proposition automatique. Les candidats rejetés, ambigus, du test non revus ou sans échantillon réussi restent exclus. Après un export humain réel, lancer :

```powershell
.\\.venv\\Scripts\\python.exe finetune\\fusionner_revue_hybride.py finetune\\data\\jugements_reranker_valides.csv
.\\.venv\\Scripts\\python.exe finetune\\valider_dataset_reranker.py finetune\\data\\reranker_1000_hybride.csv
.\\.venv\\Scripts\\python.exe finetune\\entrainer_crossencoder.py finetune\\data\\reranker_1000_hybride.csv
.\\.venv\\Scripts\\python.exe finetune\\evaluer_reranker.py finetune\\data\\reranker_1000_hybride.csv --split test --adapted-model finetune\\modeles\\crossencoder-maintidoc
```

C: contient 476,2 Go et **641 Mo libres**; aucun autre volume n'est monté. Docker déclare 9,38 Go d'images et 3,23 Go de cache de build récupérables, mais l'image d'ingestion MAINTiDOC (2,19 Go) est nécessaire. Les images PySpark (6,75 Go) et Kafka (627 Mo) non référencées par un conteneur peuvent concerner d'autres projets; elles sont conservées. Le cache de build est global. Les volumes persistants, dont cache modèle MAINTiDOC (5,78 Go), Qdrant (1,14 Go), MinIO (227 Mo) et PostgreSQL (75 Mo), sont conservés. Le cache Hugging Face global fait environ 8,23 Go et comprend BGE-M3, Qwen et CLIP utilisés par MAINTiDOC; les caches incertains sont conservés. Trois CSV temporaires font environ 59 Ko. Aucun nettoyage n'a été effectué. Aucun gain sûr identifié ne permet d'atteindre 15 à 20 Go. Il faut étendre C: ou fournir un disque dédié avant téléchargement/entraînement; toute suppression nécessite une autorisation explicite.

## Préparation du fine-tuning vérifiée (2 janvier 2027)

MLflow Python 2.20.3 est installé dans `.venv`; le client a listé les expériences du serveur `http://127.0.0.1:5000`. Le CrossEncoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache-2.0, fiche Hugging Face) a été téléchargé dans `.venv/hf-home`, chargé sur CPU et a produit un score sur une paire de smoke test. Ce score n'est pas une métrique de pertinence et aucun entraînement n'a eu lieu. Dans PowerShell, définir `$env:HF_HOME=(Join-Path (Get-Location) '.venv\\hf-home')` pour réutiliser ce cache. Le fine-tuning reste bloqué car les 1 000 exemples sont encore en attente : train=0/80 groupes, validation=0/20, test=0/20. `requirements-sav.txt` épingle MLflow et `googleapis-common-protos` compatibles; `pip check` ne signale plus de conflit et la suite passe à 86 tests réussis, 2 ignorés.

## Stockage constaté après libération

Le dernier relevé du 2 janvier 2027 donne **53,0 Go libres sur C:**; aucun autre volume n'est monté. L'espace suffit désormais au téléchargement et à l'entraînement. Aucun document nouveau n'a encore été ajouté au corpus dans cette session. Les volumes persistants et caches nécessaires demeurent conservés; aucune suppression n'a été exécutée.

## Commandes reproductibles

```powershell
Copy-Item .env.example .env # renseigner des secrets locaux avant exposition

docker compose up -d --build
docker compose --profile ingestion build ingest
docker compose --profile ingestion run --rm ingest

# génération de propositions, puis validation d'intégrité
.\.venv\Scripts\python.exe finetune\generer_candidats_reranker.py --count 300 --output finetune/data/candidats_reranker.csv
.\.venv\Scripts\python.exe finetune\finaliser_candidats_reranker.py
.\.venv\Scripts\python.exe finetune\valider_dataset_reranker.py
# après validation indépendante de chaque candidat par deux personnes, arbitrer les écarts dans Streamlit
.\.venv\Scripts\python.exe finetune\entrainer_crossencoder.py finetune/data/jugements_reranker_valides.csv
.\.venv\Scripts\python.exe finetune\evaluer_reranker.py finetune/data/jugements_reranker_valides.csv --split test --adapted-model finetune/modeles/crossencoder-maintidoc

streamlit run app.py
python -m sav.mcp_server
uvicorn api.main:app --port 8080
$env:PGHOST='127.0.0.1'
$env:MAINTIDOC_TEST_POSTGRES='1'
.\.venv\Scripts\python.exe -m pytest tests\test_postgres_integration.py -q
.\.venv\Scripts\python.exe -m pytest tests -q
```

## Travail encore nécessaire

- Étendre le corpus à 30–50 sources après mise à disposition d'espace disque dédié; 12 sources sont actuellement intégrées.
- Faire traiter la file de 578 revues humaines puis recalculer le nombre de labels suffisamment vérifiés (objectif de 800 à 1 500); le fine-tuning et les comparaisons nDCG@5/MRR@10, latence et ressources dépendent de ces contrôles.
- Exécuter la campagne intégrée d'environ 150 scénarios, incluant multimodal, citations, MCP, API, sécurité et performances.

Aucune validation humaine ni mesure de benchmark n'est simulée dans ce document.
