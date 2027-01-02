"""Évalue des configurations de récupération sur des jugements pertinents vérifiés.

Format CSV requis : query_id,question,passage_id,passage,document,page,relevance,split
Les jugements doivent venir d'une validation humaine; ce script ne crée aucun label.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path


def lire_jugements(chemin: Path, split: str) -> dict[str, list[dict]]:
    """Charge et valide les jugements d'un split sans accepter les lignes incomplètes."""
    groupes: dict[str, list[dict]] = {}
    with chemin.open(encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        requis = {"query_id", "question", "passage_id", "passage", "document", "page", "relevance", "split",
                  "human_label", "validation_status", "reviewer_1_id"}
        if not requis.issubset(lecteur.fieldnames or []):
            raise ValueError(f"Colonnes CSV requises : {', '.join(sorted(requis))}")
        for ligne in lecteur:
            if ligne["split"].strip() != split:
                continue
            if ligne.get("validation_status", "").strip() in {"rejected", "rejected_automatic_integrity"}:
                continue
            if not all(ligne[k].strip() for k in ("query_id", "question", "passage_id", "passage", "document")):
                raise ValueError("Un jugement contient un champ obligatoire vide.")
            page, pertinence = int(ligne["page"]), int(ligne["relevance"])
            if page < 1 or pertinence not in range(4):
                raise ValueError("page doit être >= 1 et relevance doit être dans {0,1,2,3}.")
            if ligne["validation_status"] not in {"verified_human", "verified_agreement", "adjudicated"}:
                raise ValueError("Le benchmark accepte seulement des jugements humains validés.")
            if ligne["human_label"].strip() != str(pertinence):
                raise ValueError("relevance doit correspondre au human_label validé.")
            reviewer_1 = ligne["reviewer_1_id"].strip()
            reviewer_2 = ligne.get("reviewer_2_id", "").strip()
            if not reviewer_1:
                raise ValueError("Un validateur humain traçable est requis.")
            if ligne["validation_status"] in {"verified_agreement", "adjudicated"} and (not reviewer_2 or reviewer_1 == reviewer_2):
                raise ValueError("Les statuts à plusieurs avis doivent conserver deux personnes distinctes.")
            if ligne["validation_status"] == "verified_agreement" and ligne.get("reviewer_1", "") != ligne.get("reviewer_2", ""):
                raise ValueError("Les deux avis humains ne concordent pas.")
            if ligne["validation_status"] == "adjudicated":
                adjudicator = ligne.get("adjudicator_id", "").strip()
                if not adjudicator or adjudicator in {reviewer_1, reviewer_2}:
                    raise ValueError("Un arbitre humain indépendant est requis.")
            groupes.setdefault(ligne["query_id"], []).append({**ligne, "page": page, "relevance": pertinence})
    if not groupes:
        raise ValueError(f"Aucun jugement pour le split {split!r}.")
    for qid, docs in groupes.items():
        if len(docs) not in {3, 4}:
            raise ValueError(f"La question {qid} doit avoir trois ou quatre candidats jugés par des humains.")
        ids = [d["passage_id"] for d in docs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Passage dupliqué pour la requête {qid}.")
    return groupes


def ndcg_at_k(pertinences: list[int], k: int = 5) -> float:
    """Calcule nDCG@k pour les pertinences dans l'ordre prédit."""
    import math

    def dcg(vals):
        return sum((2**rel - 1) / math.log2(pos + 2) for pos, rel in enumerate(vals[:k]))

    ideal = dcg(sorted(pertinences, reverse=True))
    return dcg(pertinences) / ideal if ideal else 0.0


def reciprocal_rank(rangs: list[int], k: int = 10) -> float:
    for rang, pertinence in enumerate(rangs[:k], 1):
        if pertinence > 0:
            return 1.0 / rang
    return 0.0


def evaluer_configuration(groupes: dict[str, list[dict]], scorer, k: int) -> dict:
    """Classe chaque corpus candidat et mesure les métriques et le temps observé."""
    ndcgs, mrrs, latences = [], [], []
    for docs in groupes.values():
        debut = time.perf_counter()
        scores = scorer(docs)
        latences.append((time.perf_counter() - debut) * 1000)
        ordre = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        pertinences = [docs[i]["relevance"] for i in ordre]
        ndcgs.append(ndcg_at_k(pertinences, k))
        mrrs.append(reciprocal_rank(pertinences, 10))
    try:
        import psutil
        rss_mib = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except ImportError:
        rss_mib = None
    return {"queries": len(ndcgs), "ndcg_at_5": statistics.mean(ndcgs),
            "mrr_at_10": statistics.mean(mrrs), "latence_ms_moyenne": statistics.mean(latences),
            "latence_ms_p95": sorted(latences)[min(len(latences) - 1, int(len(latences) * .95))],
            "processus_rss_mib_apres": rss_mib}


def scorer_retrieval_qdrant(docs: list[dict]) -> list[float]:
    """Score les candidats avec le rang RRF réellement renvoyé par le retriever en place."""
    from sav.qdrant_rag import rechercher

    question = docs[0]["question"]
    results = rechercher(question, limit=100)
    scores = {str(item["id"]): float(item.get("rrf", item.get("score", 0.0))) for item in results}
    return [scores.get(str(doc["passage_id"]), 0.0) for doc in docs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jugements", type=Path, help="CSV avec labels et sources vérifiés")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--sort-column", help="Colonne de score déjà calculée; sinon utilise le retriever Qdrant réel")
    parser.add_argument("--initial-model", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                        help="Identifiant ou chemin du CrossEncoder multilingue initial")
    parser.add_argument("--adapted-model", help="Chemin du CrossEncoder adapté, s'il a été entraîné")
    parser.add_argument("--output", type=Path, default=Path("finetune/resultats/reranker_baseline.json"))
    parser.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = parser.parse_args()
    groupes = lire_jugements(args.jugements, args.split)
    if args.sort_column and any(args.sort_column not in doc for docs in groupes.values() for doc in docs):
        raise ValueError(f"Colonne de score absente : {args.sort_column}")
    baseline_scorer = ((lambda docs: [float(d[args.sort_column]) for d in docs])
                       if args.sort_column else scorer_retrieval_qdrant)
    configurations = {
        "sans_reranker": evaluer_configuration(groupes, baseline_scorer, 5)
    }
    for nom, modele in (("reranker_initial", args.initial_model), ("reranker_adapte", args.adapted_model)):
        if not modele:
            configurations[nom] = {"status": "non_exécuté", "raison": "modèle non fourni"}
            continue
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder(modele, device="cpu")

        def scorer(docs):
            paires = [(d["question"], d["passage"]) for d in docs]
            return reranker.predict(paires, show_progress_bar=False).tolist()

        configurations[nom] = evaluer_configuration(groupes, scorer, 5)
    result = {"split": args.split, "score": args.sort_column or "qdrant_rag_rrf",
              "resource_measurement": "RSS process after configuration; includes Python/model allocations",
              "configurations": configurations}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    import mlflow
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("maintidoc-reranker")
    with mlflow.start_run(run_name=f"comparaison-{args.split}"):
        mlflow.log_params({"split": args.split, "baseline": result["score"],
                           "initial_model": args.initial_model or "absent",
                           "adapted_model": args.adapted_model or "absent"})
        for config, metrics in configurations.items():
            if "ndcg_at_5" in metrics:
                for metric, value in metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"{config}.{metric}", value)
        mlflow.log_artifact(str(args.output))
    print(json.dumps(configurations, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
