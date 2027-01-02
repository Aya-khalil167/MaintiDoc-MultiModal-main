"""Fusionne les jugements de la file ciblée et n'accepte les accords automatiques qu'après échantillonnage humain."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

HUMAN_ACCEPTED = {"verified_human", "verified_agreement", "adjudicated"}


def lire(path: Path) -> tuple[list[dict], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def _stratum(row: dict) -> tuple[str, str, str, str]:
    return row["split"], row["family"], row["construction_role"], row["auto_label"]


def fusionner(source: Path, reviewed: Path, output: Path, report_path: Path,
              minimum_sample_precision: float = .90, integrity_report: Path | None = None) -> dict:
    base, columns = lire(source)
    reviewed_rows, reviewed_columns = lire(reviewed)
    if not base or not reviewed_rows:
        raise ValueError("Le dataset source et l'export de revue doivent être non vides.")
    if not 0 < minimum_sample_precision <= 1:
        raise ValueError("minimum-sample-precision doit être dans ]0,1].")
    by_id = {row["example_id"]: row for row in base}
    if len(by_id) != len(base):
        raise ValueError("example_id dupliqué dans le dataset source.")
    if len({row["example_id"] for row in reviewed_rows}) != len(reviewed_rows):
        raise ValueError("example_id dupliqué dans l'export humain.")
    integrity_rejected_ids: set[str] = set()
    if integrity_report and integrity_report.is_file():
        integrity = json.loads(integrity_report.read_text(encoding="utf-8"))
        integrity_rejected_ids = set(integrity.get("integrity_rejected_example_ids", []))
    human_columns = ["reviewer_1", "reviewer_2", "reviewer_1_id", "reviewer_2_id", "reviewed_at",
                     "human_label", "validation_status", "adjudicator_id", "adjudicated_at"]
    if not set(human_columns).issubset(reviewed_columns):
        raise ValueError("L'export Streamlit doit contenir les deux avis et leur provenance.")
    for row in reviewed_rows:
        target = by_id.get(row["example_id"])
        if target is None:
            raise ValueError(f"Exemple inconnu dans l'export : {row['example_id']}")
        if any(row.get(key, "") != target.get(key, "") for key in ("query_id", "passage_id", "document", "page")):
            raise ValueError(f"La provenance a changé pendant la revue : {row['example_id']}")
        for key in [*human_columns, "review_reason", "review_note"]:
            target[key] = row.get(key, "")

    for row in base:
        if row["example_id"] in integrity_rejected_ids:
            row["validation_status"] = "rejected_automatic_integrity"
            row["human_label"] = ""
            row["relevance"] = ""
            row["integrity_rejection_reason"] = "Passage absent de la page PDF citée après normalisation; exclu automatiquement, sans décision humaine."

    sampled: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for row in base:
        if row["validation_status"] == "rejected_automatic_integrity":
            continue
        if row.get("review_reason") == "agreement_sample":
            sampled[_stratum(row)].append(row)
    sample_gate = {}
    for key, group in sampled.items():
        complete = [row for row in group if row.get("validation_status") in HUMAN_ACCEPTED
                    and row.get("human_label", "") in {"0", "1", "2", "3"}]
        precision = sum(row["human_label"] == row["auto_label"] for row in complete) / len(complete) if complete else 0.0
        minimum_required = min(len(group), max(30, int(len(group) * .10 + .999999)))
        passed = len(complete) == len(group) and len(complete) >= minimum_required and precision >= minimum_sample_precision
        available = sum(row["split"] != "test" and row["auto_label"] == row["independent_label"]
                        and _stratum(row) == key for row in base)
        sample_gate[key] = {"sampled": len(group), "available": available, "minimum_required": minimum_required,
                            "human_complete": len(complete),
                            "auto_label_agreement": precision, "passed": passed}

    for row in base:
        if row["split"] == "test":
            if row.get("validation_status") not in HUMAN_ACCEPTED | {"rejected", "needs_adjudication"}:
                row["validation_status"] = "pending_human_test"
            continue
        if row["auto_label"] != row["independent_label"]:
            if row.get("validation_status") not in HUMAN_ACCEPTED | {"rejected", "needs_adjudication"}:
                row["validation_status"] = "pending_human_disagreement"
            continue
        if row.get("review_reason") == "agreement_sample":
            if row.get("validation_status") not in HUMAN_ACCEPTED | {"rejected", "needs_adjudication"}:
                row["validation_status"] = "pending_human_sample"
            continue
        gate = sample_gate.get(_stratum(row), {})
        if gate.get("passed"):
            row["validation_status"] = "auto_verified"
            row["relevance"] = row["auto_label"]
            row["human_label"] = ""
            row["auto_qc_status"] = "sampled_stratum_precision_passed"
            row["auto_qc_sample_size"] = str(gate["sampled"])
            row["auto_qc_stratum_size"] = str(gate["available"])
            row["auto_qc_sample_precision"] = f"{gate['auto_label_agreement']:.6f}"
            row["auto_qc_justification"] = "Agreement between construction label and independent lexical label; representative human sample met the precision gate."
        else:
            row["validation_status"] = "pending_human_sample"
            row["relevance"] = ""
            row["human_label"] = ""

    output.parent.mkdir(parents=True, exist_ok=True)
    out_columns = list(dict.fromkeys([*columns, *human_columns, "review_reason", "review_note",
                                      "auto_qc_status", "auto_qc_sample_size", "auto_qc_stratum_size",
                                      "auto_qc_sample_precision", "auto_qc_justification"]))
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=out_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(base)
    report = {
        "examples": len(base), "reviewed_queue_rows": len(reviewed_rows),
        "human_verified": sum(row.get("validation_status") in HUMAN_ACCEPTED for row in base),
        "auto_verified": sum(row.get("validation_status") == "auto_verified" for row in base),
        "human_rejected": sum(row.get("validation_status") == "rejected" for row in base),
        "automatic_integrity_rejected": sum(row.get("validation_status") == "rejected_automatic_integrity" for row in base),
        "human_pending": sum(row.get("validation_status", "").startswith("pending_human")
                             or row.get("validation_status") == "needs_adjudication" for row in base),
        "test_human_verified": sum(row["split"] == "test" and row.get("validation_status") in HUMAN_ACCEPTED for row in base),
        "test_auto_verified": sum(row["split"] == "test" and row.get("validation_status") == "auto_verified" for row in base),
        "minimum_sample_precision": minimum_sample_precision,
        "agreement_sample_strata": {"|".join(key): value for key, value in sample_gate.items()},
        "auto_labels_remain_distinct_from_human_labels": True,
        "review_policy": "single human judgment for targeted rows; extra review only for human disagreement",
        "output": str(output),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path, help="CSV exporté depuis Streamlit après revue")
    parser.add_argument("--source", type=Path, default=Path("finetune/data/reranker_1000_candidats.csv"))
    parser.add_argument("--output", type=Path, default=Path("finetune/data/reranker_1000_hybride.csv"))
    parser.add_argument("--report", type=Path, default=Path("finetune/resultats/validation_hybride.json"))
    parser.add_argument("--minimum-sample-precision", type=float, default=.90)
    parser.add_argument("--integrity-report", type=Path, default=Path("finetune/resultats/validation_dataset_reranker.json"))
    args = parser.parse_args()
    print(json.dumps(fusionner(args.source, args.reviewed, args.output, args.report,
                               args.minimum_sample_precision, args.integrity_report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
