"""Fine-tune le CrossEncoder sur un jeu hybride passé par ses contrôles humains/automatiques."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

HUMAN_ACCEPTED = {"verified_human", "verified_agreement", "adjudicated"}


def charger_exemples(path: Path) -> tuple[list[dict], list[dict], str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Dataset vide.")
    by_query: dict[str, list[dict]] = {}
    for row in rows:
        by_query.setdefault(row["query_id"], []).append(row)
    if any(len(group) != 4 for group in by_query.values()):
        raise ValueError("Chaque question doit conserver ses quatre candidats validés.")
    if any(r["split"] not in {"train", "validation", "test"} for r in rows):
        raise ValueError("Split inconnu dans le dataset.")
    accepted = HUMAN_ACCEPTED | {"auto_verified"}
    complete = []
    for group in by_query.values():
        valid = [r for r in group if r.get("validation_status", "pending_human") in accepted]
        rejected = [r for r in group if r.get("validation_status") == "rejected_automatic_integrity"]
        labels = [r.get("human_label", "").strip() if r["validation_status"] != "auto_verified"
                  else r.get("auto_label", "").strip() for r in valid]
        if len(valid) >= 3 and len(valid) + len(rejected) == len(group) and "0" in labels and any(x in {"1", "2", "3"} for x in labels):
            complete.append(valid)
    for group in complete:
        for row in group:
            if row["validation_status"] == "auto_verified":
                if row["split"] == "test" or row.get("human_label", "").strip():
                    raise ValueError("Les labels automatiques vérifiés sont interdits dans le test et restent distincts des humains.")
                try:
                    auto_ok = (row.get("relevance", "").strip() == row.get("auto_label", "")
                               and row.get("auto_qc_status") == "sampled_stratum_precision_passed"
                               and int(row.get("auto_qc_sample_size", "0")) > 0
                               and float(row.get("auto_qc_sample_precision", "0")) >= .90)
                except ValueError:
                    auto_ok = False
                if not auto_ok:
                    raise ValueError("Un exemple auto_verified ne passe pas le seuil documenté de contrôle hybride.")
                continue
            label = row.get("human_label", "").strip()
            reviewer_1, reviewer_2 = row.get("reviewer_1_id", "").strip(), row.get("reviewer_2_id", "").strip()
            if label not in {"0", "1", "2", "3"} or row.get("relevance", "").strip() != label:
                raise ValueError("Chaque exemple vérifié doit avoir un label humain 0–3 cohérent avec relevance.")
            if not reviewer_1:
                raise ValueError("Une décision humaine traçable est requise pour chaque exemple humainement validé.")
            if row["validation_status"] in {"verified_agreement", "adjudicated"} and (not reviewer_2 or reviewer_1 == reviewer_2):
                raise ValueError("Les validations à plusieurs avis doivent conserver deux personnes distinctes.")
            if row["validation_status"] == "verified_agreement" and row.get("reviewer_1") != row.get("reviewer_2"):
                raise ValueError("Les avis humains ne concordent pas pour un exemple déclaré comme vérifié.")
            if row["validation_status"] == "adjudicated":
                adjudicator = row.get("adjudicator_id", "").strip()
                if not adjudicator or adjudicator in {reviewer_1, reviewer_2}:
                    raise ValueError("Un arbitre distinct des validateurs initiaux est requis.")
    query_counts = {split: sum(group[0]["split"] == split for group in complete)
                    for split in ("train", "validation", "test")}
    minimums = {"train": 80, "validation": 20, "test": 20}
    insufficient = [f"{split}={query_counts[split]}/{minimums[split]} questions complètes"
                    for split in minimums if query_counts[split] < minimums[split]]
    if insufficient:
        raise ValueError("Fine-tuning bloqué : trop peu de questions entièrement validées humainement; "
                         + ", ".join(insufficient) + ".")
    verified_rows = [row for group in complete for row in group]
    train = [r for r in verified_rows if r["split"] == "train"]
    validation = [r for r in verified_rows if r["split"] == "validation"]
    return train, validation, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("finetune/data/reranker_1000_candidats.csv"))
    parser.add_argument("--base-model", default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    parser.add_argument("--output", type=Path, default=Path("finetune/modeles/crossencoder-maintidoc"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError("epochs, batch-size et cpu-threads doivent être positifs.")
    training, validation, digest = charger_exemples(args.dataset)

    import mlflow
    import torch
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(2027)
    model = CrossEncoder(args.base_model, num_labels=1, device="cpu")
    examples = [InputExample(texts=[row["question"], row["passage"]],
                             label=float(row["auto_label"] if row["validation_status"] == "auto_verified"
                                         else row["human_label"])) for row in training]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("maintidoc-reranker")
    started = time.perf_counter()
    with mlflow.start_run(run_name="crossencoder-adapte"):
        mlflow.log_params({"base_model": args.base_model, "epochs": args.epochs,
                           "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                           "cpu_threads": args.cpu_threads, "train_examples": len(training),
                           "validation_examples": len(validation), "dataset_sha256": digest,
                           "label_sources": "targeted single human judgments plus gated automatic agreements in train/validation; human-only test",
                           "auto_verified_train_examples": sum(r["validation_status"] == "auto_verified" for r in training),
                           "human_train_examples": sum(r["validation_status"] in HUMAN_ACCEPTED for r in training)})
        model.fit(train_dataloader=loader, epochs=args.epochs, warmup_steps=max(1, len(loader) // 10),
                  optimizer_params={"lr": args.learning_rate}, weight_decay=0.01,
                  loss_fct=torch.nn.MSELoss(), output_path=str(args.output),
                  save_best_model=False, show_progress_bar=True)
        elapsed = time.perf_counter() - started
        result = {"model": str(args.output), "base_model": args.base_model,
                  "dataset_sha256": digest, "train_examples": len(training),
                  "validation_examples": len(validation), "epochs": args.epochs,
                  "training_seconds": elapsed, "human_validation_required_for_test_and_targeted_rows": True}
        report = args.output / "training_metadata.json"
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        mlflow.log_metric("training_seconds", elapsed)
        mlflow.log_artifact(str(report))
        mlflow.log_artifacts(str(args.output), artifact_path="adapted_crossencoder")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
