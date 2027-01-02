"""Contrôles automatiques d'intégrité/provenance; ne valide jamais les labels de pertinence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf as fitz
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sav import config as C


def indexed_passages() -> dict[str, dict]:
    output, offset = {}, None
    headers = {"api-key": C.QDRANT_API_KEY, "Content-Type": "application/json"}
    while True:
        body = {"limit": 256, "with_payload": True, "with_vectors": False}
        if offset is not None:
            body["offset"] = offset
        response = requests.post(f"{C.QDRANT_URL}/collections/{C.QDRANT_COLLECTION_TEXT}/points/scroll",
                                 headers=headers, json=body, timeout=45)
        response.raise_for_status()
        result = response.json()["result"]
        for point in result["points"]:
            payload = point.get("payload") or {}
            output[str(point["id"])] = payload
        offset = result.get("next_page_offset")
        if offset is None:
            return output


def validate(dataset: Path, manifest_path: Path) -> dict:
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        manifest = {Path(row["path"]).name: row for row in csv.DictReader(stream)}
    points = indexed_passages()
    page_counts, file_hashes = {}, {}
    for name, source in manifest.items():
        pdf = ROOT / source["path"]
        page_counts[name] = len(fitz.open(pdf))
        digest = hashlib.sha256()
        with pdf.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        file_hashes[name] = digest.hexdigest()

    errors = []
    groups = defaultdict(list)
    for row in rows:
        groups[row["query_id"]].append(row)
        name = row["document"]
        if name not in manifest:
            errors.append(f"unknown document: {name}")
            continue
        source = manifest[name]
        if row["source_url"] != source["source_url"] or row["rights"] != source["rights"]:
            errors.append(f"source metadata mismatch: {name}")
        if row["rights"] not in {"public-domain-us", "CC-BY-4.0", "public-release-unlimited"}:
            errors.append(f"unapproved rights marker: {name}")
        if row["sha256"] != file_hashes[name]:
            errors.append(f"document hash mismatch: {name}")
        try:
            page = int(row["page"])
            if page < 1 or page > page_counts[name]:
                errors.append(f"out-of-range page {name}:{page}")
        except ValueError:
            errors.append(f"invalid page: {name}:{row['page']}")
        point = points.get(row["passage_id"])
        if not point:
            errors.append(f"passage not found in Qdrant: {row['passage_id']}")
        elif point.get("text", "").strip() != row["passage"].strip():
            errors.append(f"passage text mismatch: {row['passage_id']}")
        status = row.get("validation_status", "pending_human").strip()
        human_label = row.get("human_label", "").strip()
        relevance = row.get("relevance", "").strip()
        reviewer_1, reviewer_2 = row.get("reviewer_1_id", "").strip(), row.get("reviewer_2_id", "").strip()
        if status in {"pending_human", "pending_human_test", "pending_human_disagreement", "pending_human_sample"}:
            if relevance or human_label:
                errors.append(f"pending example has a human label: {row['example_id']}")
        elif status == "auto_verified":
            if row["split"] == "test":
                errors.append(f"test split cannot use automatic labels: {row['example_id']}")
            if human_label or relevance != row.get("auto_label", ""):
                errors.append(f"automatic label provenance is inconsistent: {row['example_id']}")
            if row.get("auto_qc_status") != "sampled_stratum_precision_passed":
                errors.append(f"automatic agreement lacks its sample quality gate: {row['example_id']}")
            try:
                if int(row.get("auto_qc_sample_size", "0")) < 1 or float(row.get("auto_qc_sample_precision", "0")) < .90:
                    errors.append(f"automatic agreement sample gate failed: {row['example_id']}")
            except ValueError:
                errors.append(f"automatic quality metadata invalid: {row['example_id']}")
        elif status in {"verified_agreement", "adjudicated"}:
            if human_label not in {"0", "1", "2", "3"} or relevance != human_label:
                errors.append(f"verified label missing or inconsistent: {row['example_id']}")
            if not reviewer_1 or not reviewer_2 or reviewer_1 == reviewer_2:
                errors.append(f"two distinct independent reviewers required: {row['example_id']}")
            if status == "verified_agreement" and reviewer_1 and reviewer_2 and row.get("reviewer_1", "") != row.get("reviewer_2", ""):
                errors.append(f"reviewer agreement label disagrees: {row['example_id']}")
            if status == "adjudicated":
                adjudicator = row.get("adjudicator_id", "").strip()
                if not adjudicator or adjudicator in {reviewer_1, reviewer_2}:
                    errors.append(f"independent adjudicator required: {row['example_id']}")
        elif status in {"needs_adjudication", "rejected"}:
            if relevance or human_label:
                errors.append(f"unresolved/rejected example has a trainable label: {row['example_id']}")
        else:
            errors.append(f"unexpected validation status: {row['example_id']}")

    for query_id, group in groups.items():
        if len(group) != 4:
            errors.append(f"{query_id} has {len(group)} passages, expected 4")
        if len({x["passage_id"] for x in group}) != len(group):
            errors.append(f"duplicate passage within {query_id}")
        if len({x["document"] for x in group}) != 1 or len({x["split"] for x in group}) != 1:
            errors.append(f"document/split mismatch within {query_id}")
        if sum(x["construction_role"] == "positive" for x in group) != 1:
            errors.append(f"{query_id} must contain one positive candidate")
        if sum(x["auto_label"] == "0" for x in group) != 3:
            errors.append(f"{query_id} must contain three automatic negatives")

    doc_splits = defaultdict(set)
    for row in rows:
        doc_splits[row["document"]].add(row["split"])
    if any(len(splits) != 1 for splits in doc_splits.values()):
        errors.append("document leakage across data splits")

    report = {
        "examples": len(rows), "questions": len(groups),
        "passage_ids_unique": len({x["passage_id"] for x in rows}),
        "automatic_integrity_verified": len(rows) - len(errors),
        "human_validated": sum(x.get("validation_status", "") in {"verified_agreement", "adjudicated"} for x in rows),
        "auto_verified": sum(x.get("validation_status", "") == "auto_verified" for x in rows),
        "human_review_pending": sum(x.get("validation_status", "").startswith("pending_human")
                                     or x.get("validation_status", "") in {"needs_adjudication"} for x in rows),
        "human_rejected": sum(x.get("validation_status", "") == "rejected" for x in rows),
        "automatic_independent_disagreements": sum(x["auto_label"] != x["independent_label"] for x in rows),
        "split_examples": dict(Counter(x["split"] for x in rows)),
        "split_questions": dict(Counter({qid: group[0]["split"] for qid, group in groups.items()}.values())),
        "families": dict(Counter(x["family"] for x in rows)),
        "documents": sorted(doc_splits), "errors": errors[:100], "error_count": len(errors),
    }
    if len(rows) not in range(800, 1501):
        report["errors"].append(f"example count outside requested range: {len(rows)}")
        report["error_count"] += 1
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?", default=Path("finetune/data/reranker_1000_candidats.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("data/corpus/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("finetune/resultats/validation_dataset_reranker.json"))
    args = parser.parse_args()
    report = validate(args.dataset, args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["error_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
