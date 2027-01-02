"""Prépare une revue humaine ciblée sans transformer les labels automatiques en labels humains."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def preparer(source: Path, queue_path: Path, report_path: Path, sample_rate: float = .10) -> dict:
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
    if not rows:
        raise ValueError("Dataset vide.")
    required = {"example_id", "query_id", "question", "passage_id", "passage", "document", "page",
                "split", "family", "construction_role", "auto_label", "independent_label", "relevance"}
    missing = required - set(columns)
    if missing:
        raise ValueError("Colonnes absentes : " + ", ".join(sorted(missing)))
    if not 0 < sample_rate <= 1:
        raise ValueError("sample-rate doit être dans ]0,1].")

    errors = []
    by_query: dict[str, list[dict]] = defaultdict(list)
    by_id = Counter(row["example_id"] for row in rows)
    for row in rows:
        by_query[row["query_id"]].append(row)
        if not row["example_id"] or not row["question"].strip() or not row["passage"].strip():
            errors.append(f"empty required content: {row.get('example_id', '')}")
        if row["auto_label"] not in {"0", "1", "2", "3"} or row["independent_label"] not in {"0", "1", "2", "3"}:
            errors.append(f"invalid automated label: {row['example_id']}")
        if row["relevance"].strip() or row.get("human_label", "").strip():
            errors.append(f"human fields are unexpectedly populated: {row['example_id']}")
        if row["construction_role"] not in {"positive", "hard_negative", "negative"}:
            errors.append(f"unknown construction role: {row['example_id']}")
        expected = "3" if row["construction_role"] == "positive" else "0"
        if row["auto_label"] != expected:
            errors.append(f"construction role and proposed label disagree: {row['example_id']}")
    if any(count != 1 for count in by_id.values()):
        errors.append("duplicate example_id values")
    if any(len(group) != 4 or len({row["passage_id"] for row in group}) != 4 for group in by_query.values()):
        errors.append("every question must have four distinct candidates")
    if errors:
        raise ValueError("Automated quality controls failed: " + "; ".join(errors[:20]))

    disagreements = [row for row in rows if row["auto_label"] != row["independent_label"]]
    agreements = [row for row in rows if row["auto_label"] == row["independent_label"]]
    # Every test candidate and every automated disagreement receives two human judgments.
    selected: dict[str, tuple[int, str, str]] = {}
    for row in rows:
        if row["split"] == "test":
            selected[row["example_id"]] = (0, "test_complete", "Test held-out: double human review required")
        elif row["auto_label"] != row["independent_label"]:
            selected[row["example_id"]] = (1, "automatic_disagreement", "Automatic label disagreement")

    # Stratified, deterministic 10% sample of non-test agreements; tiny strata keep at least one case.
    strata: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in agreements:
        if row["split"] != "test":
            strata[(row["split"], row["family"], row["construction_role"], row["auto_label"])].append(row)
    sampled_ids = set()
    sample_counts = {}
    for key, group in sorted(strata.items()):
        count = min(len(group), max(5, math.ceil(len(group) * sample_rate)))
        chosen = sorted(group, key=lambda row: hashlib.sha256(
            f"maintidoc-review-2027:{row['example_id']}".encode()).hexdigest())[:count]
        sample_counts["|".join(key)] = {"available": len(group), "sampled": count}
        for row in chosen:
            sampled_ids.add(row["example_id"])
            if row["example_id"] not in selected:
                selected[row["example_id"]] = (2, "agreement_sample", "Stratified human sample of automatic agreements")

    queue = []
    for row in rows:
        if row["example_id"] in selected:
            priority, reason, note = selected[row["example_id"]]
            queue.append({**row, "review_reason": reason, "review_note": note})
    queue.sort(key=lambda row: (selected[row["example_id"]][0], row["split"], row["family"], row["query_id"], row["example_id"]))
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    output_columns = list(dict.fromkeys([*columns, "review_reason", "review_note"]))
    with queue_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(queue)

    report = {
        "source_examples": len(rows), "questions": len(by_query),
        "automated_agreements": len(agreements), "automated_disagreements": len(disagreements),
        "test_agreements_requiring_human_review": sum(row["split"] == "test" and row["auto_label"] == row["independent_label"] for row in rows),
        "test_disagreements_requiring_human_review": sum(row["split"] == "test" and row["auto_label"] != row["independent_label"] for row in rows),
        "role_label_quality_controls": "passed",
        "human_fields_left_blank": True,
        "review_queue_examples": len(queue),
        "review_queue_by_reason": dict(Counter(row["review_reason"] for row in queue)),
        "representative_sample_rate": sample_rate,
        "minimum_agreement_sample_per_stratum": 5,
        "agreement_sample_examples": len(sampled_ids),
        "agreement_sample_strata": sample_counts,
        "split_examples": dict(Counter(row["split"] for row in rows)),
        "split_questions": dict(Counter(group[0]["split"] for group in by_query.values())),
        "rights_and_index_provenance": "verified separately by valider_dataset_reranker.py",
        "automatic_labels_are_not_human_labels": True,
        "review_protocol": "two independent human judgments; a third person adjudicates disagreements",
        "review_queue": str(queue_path),
        "errors": [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("finetune/data/reranker_1000_candidats.csv"))
    parser.add_argument("--queue", type=Path, default=Path("finetune/data/revue_humaine_prioritaire.csv"))
    parser.add_argument("--report", type=Path, default=Path("finetune/resultats/plan_validation_hybride.json"))
    parser.add_argument("--sample-rate", type=float, default=.10)
    args = parser.parse_args()
    report = preparer(args.dataset, args.queue, args.report, args.sample_rate)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
