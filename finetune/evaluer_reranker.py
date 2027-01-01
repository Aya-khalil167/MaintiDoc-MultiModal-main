"""Évalue des configurations de récupération sur des jugements pertinents vérifiés.

Format CSV requis : query_id,question,passage_id,passage,document,page,relevance,split
Les jugements doivent venir d'une validation humaine; ce script ne crée aucun label.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path


def lire_jugements(chemin: Path, split: str) -> dict[str, list[dict]]:
    """Charge et valide les jugements d'un split sans accepter les lignes incomplètes."""
    groupes: dict[str, list[dict]] = {}
    with chemin.open(encoding="utf-8-sig", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        requis = {"query_id", "question", "passage_id", "passage", "document", "page", "relevance", "split"}
        if not requis.issubset(lecteur.fieldnames or []):
            raise ValueError(f"Colonnes CSV requises : {', '.join(sorted(requis))}")
        for ligne in lecteur:
            if ligne["split"].strip() != split:
                continue
            if not all(ligne[k].strip() for k in ("query_id", "question", "passage_id", "passage", "document")):
                raise ValueError("Un jugement contient un champ obligatoire vide.")
            page, pertinence = int(ligne["page"]), int(ligne["relevance"])
            if page < 1 or pertinence not in range(4):
                raise ValueError("page doit être >= 1 et relevance doit être dans {0,1,2,3}.")
            groupes.setdefault(ligne["query_id"], []).append({**ligne, "page": page, "relevance": pertinence})
    if not groupes:
        raise ValueError(f"Aucun jugement pour le split {split!r}.")
    for qid, docs in groupes.items():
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
    return {"queries": len(ndcgs), "ndcg_at_5": statistics.mean(ndcgs),
            "mrr_at_10": statistics.mean(mrrs), "latence_ms_moyenne": statistics.mean(latences),
            "latence_ms_p95": sorted(latences)[min(len(latences) - 1, int(len(latences) * .95))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jugements", type=Path, help="CSV avec labels et sources vérifiés")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--sort-column", default="baseline_score", help="Score pré-calculé pour le mode sans reranker")
    parser.add_argument("--initial-model", help="Identifiant ou chemin du CrossEncoder multilingue initial")
    parser.add_argument("--adapted-model", help="Chemin du CrossEncoder adapté, s'il a été entraîné")
    parser.add_argument("--output", type=Path, default=Path("finetune/resultats/reranker_baseline.json"))
    args = parser.parse_args()
    groupes = lire_jugements(args.jugements, args.split)
    if any(args.sort_column not in doc for docs in groupes.values() for doc in docs):
        raise ValueError(f"Colonne de score absente : {args.sort_column}")
    configurations = {
        "sans_reranker": evaluer_configuration(
            groupes, lambda docs: [float(d[args.sort_column]) for d in docs], 5)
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"split": args.split, "score": args.sort_column,
                                       "configurations": configurations},
                                      ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(configurations, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
