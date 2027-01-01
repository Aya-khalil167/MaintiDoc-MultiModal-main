"""Finalise 250 questions x 4 passages from indexed source chunks; human labels stay blank."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from generer_candidats_reranker import lexical_score, lire_passages

NAMESPACE = uuid.UUID("b989ce08-cc46-4422-9943-c2f4a22b2f02")


def split_by_document(selected: list[tuple[str, str, dict]]) -> dict[str, str]:
    docs = sorted({source.get("document", "") for _, _, source in selected})
    counts = Counter(source.get("document", "") for _, _, source in selected)
    families = {source.get("document", ""): source.get("family", "") for _, _, source in selected}
    if len(docs) < 3:
        raise ValueError("Il faut au moins trois documents sources pour s?parer train/validation/test.")
    if len(docs) > 9:
        ordered = sorted(docs, key=lambda doc: hashlib.sha256(doc.encode()).hexdigest())
        return {doc: ("train" if i < round(len(ordered)*.6) else
                      "validation" if i < round(len(ordered)*.8) else "test")
                for i, doc in enumerate(ordered)}
    import itertools
    labels = ("train", "validation", "test")
    total = len(selected)
    best = None
    for choices in itertools.product(labels, repeat=len(docs)):
        assignment = dict(zip(docs, choices))
        if set(choices) != set(labels):
            continue
        train_families = {families[d] for d in docs if assignment[d] == "train"}
        if len(train_families) < 2:
            continue
        sizes = {split: sum(counts[d] for d in docs if assignment[d] == split) for split in labels}
        score = sum((sizes[split] / total - target) ** 2
                    for split, target in zip(labels, (.60, .20, .20)))
        if best is None or score < best[0]:
            best = (score, assignment)
    if best is None:
        raise ValueError("Impossible de s?parer les documents en couvrant les deux familles dans train.")
    return best[1]


def build(input_path: Path, output_path: Path, count: int) -> dict:
    with input_path.open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in old:
        groups[row["query_id"]].append(row)
    ordered_queries = sorted(groups, key=lambda value: int(value.removeprefix("q")))
    if len(ordered_queries) < count:
        raise ValueError(f"Seulement {len(ordered_queries)} questions disponibles, {count} demandées.")

    passages = lire_passages()
    by_id = {p["passage_id"]: p for p in passages}
    by_document: dict[str, list[dict]] = defaultdict(list)
    for passage in passages:
        by_document[passage.get("document", "")].append(passage)

    selected = []
    for query_id in ordered_queries:
        rows = groups[query_id]
        source_row = next((r for r in rows if r["construction_role"] == "source_candidate"), None)
        if source_row is None or source_row["passage_id"] not in by_id:
            raise ValueError(f"Passage source Qdrant absent pour {query_id}.")
        source = by_id[source_row["passage_id"]]
        doc = source.get("document", "")
        if not doc or len(by_document.get(doc, [])) < 4:
            continue
        selected.append((query_id, source_row["question"], source))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Seuls {len(selected)} groupes possèdent assez de passages du document source.")

    splits = split_by_document(selected)
    used_negatives: Counter[str] = Counter()
    rows_out = []
    positive_ids = {source["passage_id"] for _, _, source in selected}
    for qid, question, source in selected:
        doc = source["document"]
        qtokens = set(question.casefold().split())
        pool = []
        for p in by_document[doc]:
            if p["passage_id"] in positive_ids:
                continue
            # Avoid repeated text inside one query even if an index has duplicate point IDs.
            if p.get("text", "").strip() == source.get("text", "").strip():
                continue
            overlap = len(qtokens & set(p.get("text", "").casefold().split()))
            pool.append((p, overlap))
        pool.sort(key=lambda item: (used_negatives[item[0]["passage_id"]], -item[1],
                                    hashlib.sha256(item[0]["passage_id"].encode()).hexdigest()))
        chosen, local_ids, local_texts = [], {source["passage_id"]}, {source["text"].strip()}
        for p, overlap in pool:
            text = p.get("text", "").strip()
            if p["passage_id"] in local_ids or text in local_texts:
                continue
            chosen.append((p, overlap))
            local_ids.add(p["passage_id"])
            local_texts.add(text)
            used_negatives[p["passage_id"]] += 1
            if len(chosen) == 3:
                break
        if len(chosen) != 3:
            raise ValueError(f"Moins de trois passages négatifs distincts pour {qid} dans {doc}.")

        candidates = [(source, 3, "positive", "Passage utilisé pour construire la question; proposition automatique.")]
        candidates.extend((p, 0, "hard_negative" if i == 0 else "negative",
                           "Autre passage indexé du même manuel; pertinence à vérifier par un humain.")
                          for i, (p, _) in enumerate(chosen))
        for passage, proposed, role, reason in candidates:
            independent = lexical_score(question, passage["text"])
            example_id = str(uuid.uuid5(NAMESPACE, f"{qid}:{passage['passage_id']}"))
            rows_out.append({
                "example_id": example_id, "query_id": qid, "question": question,
                "passage_id": passage["passage_id"], "passage": passage["text"],
                "relevance": "", "auto_label": proposed, "independent_label": independent,
                "label_justification": reason, "validation_status": "pending_human",
                "document": passage.get("document", ""), "page": passage.get("page", ""),
                "family": passage.get("family", ""), "split": splits[doc],
                "source_url": passage.get("source_url", ""), "sha256": passage.get("sha256", ""),
                "rights": passage.get("rights", ""), "construction_role": role,
                "reviewer_1": "", "reviewer_2": "", "reviewer_1_id": "",
                "reviewer_2_id": "", "reviewed_at": "",
            })

    # The source document is the split key. Every candidate for one question stays in that document.
    for qid in {r["query_id"] for r in rows_out}:
        group = [r for r in rows_out if r["query_id"] == qid]
        if len(group) != 4 or len({r["passage_id"] for r in group}) != 4:
            raise ValueError(f"Doublon ou cardinalité incorrecte pour {qid}.")
        if len({r["document"] for r in group}) != 1 or len({r["split"] for r in group}) != 1:
            raise ValueError(f"Fuite de document entre ensembles pour {qid}.")
    document_splits = defaultdict(set)
    for row in rows_out:
        document_splits[row["document"]].add(row["split"])
    if any(len(values) != 1 for values in document_splits.values()):
        raise ValueError("Un document apparaît dans plusieurs splits.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(output_path.suffix + ".partial")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    partial.replace(output_path)
    return {
        "questions": count, "examples": len(rows_out),
        "automatic_labels_only": len(rows_out),
        "human_validated": 0,
        "human_review_required": len(rows_out),
        "unique_passages": len({row["passage_id"] for row in rows_out}),
        "split_questions": {split: len({r["query_id"] for r in rows_out if r["split"] == split})
                            for split in sorted({r["split"] for r in rows_out})},
        "split_documents": {split: len({r["document"] for r in rows_out if r["split"] == split})
                            for split in sorted({r["split"] for r in rows_out})},
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("finetune/data/candidats_reranker.csv"))
    parser.add_argument("--output", type=Path, default=Path("finetune/data/reranker_1000_candidats.csv"))
    parser.add_argument("--count", type=int, default=250, help="Questions distinctes; quatre passages chacune.")
    args = parser.parse_args()
    result = build(args.input, args.output, args.count)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
