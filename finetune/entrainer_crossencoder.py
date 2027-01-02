"""Fine-tune un CrossEncoder seulement sur des labels humains acceptés."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path


def charger_exemples(path: Path) -> tuple[list[dict], list[dict], str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Dataset vide.")
    accepted = {"verified_agreement", "adjudicated"}
    pending = [r for r in rows if r.get("validation_status", "pending_human") not in accepted]
    if pending:
        raise ValueError(f"Fine-tuning bloqué : {len(pending)} exemples n'ont pas de label humain accepté.")
    if any(r.get("human_label", "").strip() not in {"0", "1", "2", "3"}
           or r.get("relevance", "").strip() != r.get("human_label", "").strip() for r in rows):
        raise ValueError("Chaque exemple doit porter un label humain 0–3 cohérent avec relevance.")
    by_query: dict[str, list[dict]] = {}
    for row in rows:
        by_query.setdefault(row["query_id"], []).append(row)
    if any(len(group) != 4 for group in by_query.values()):
        raise ValueError("Chaque question doit conserver ses quatre candidats validés.")
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    if not train or not validation:
        raise ValueError("Les splits train et validation doivent contenir des labels humains.")
    if any(r["split"] not in {"train", "validation", "test"} for r in rows):
        raise ValueError("Split inconnu dans le dataset.")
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
                             label=float(row["human_label"])) for row in training]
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
                           "label_source": "two human reviewers or independent human adjudication"})
        model.fit(train_dataloader=loader, epochs=args.epochs, warmup_steps=max(1, len(loader) // 10),
                  optimizer_params={"lr": args.learning_rate}, weight_decay=0.01,
                  loss_fct=torch.nn.MSELoss(), output_path=str(args.output),
                  save_best_model=False, show_progress_bar=True)
        elapsed = time.perf_counter() - started
        result = {"model": str(args.output), "base_model": args.base_model,
                  "dataset_sha256": digest, "train_examples": len(training),
                  "validation_examples": len(validation), "epochs": args.epochs,
                  "training_seconds": elapsed, "human_validation_required": True}
        report = args.output / "training_metadata.json"
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        mlflow.log_metric("training_seconds", elapsed)
        mlflow.log_artifact(str(report))
        mlflow.log_artifacts(str(args.output), artifact_path="adapted_crossencoder")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
