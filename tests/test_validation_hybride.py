import csv

from finetune.fusionner_revue_hybride import fusionner
from finetune.preparer_validation_hybride import preparer


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _row(example, query, split, role, auto, independent, passage=None):
    return {"example_id": example, "query_id": query, "question": f"Question {query}?",
            "passage_id": f"p-{example}", "passage": passage or f"Passage {example}",
            "document": f"{split}.pdf", "page": "1", "split": split, "family": "pompes",
            "construction_role": role, "auto_label": str(auto), "independent_label": str(independent),
            "relevance": "", "human_label": "", "validation_status": "pending_human"}


def test_plan_priorise_desaccords_test_et_echantillon_representatif(tmp_path):
    rows = []
    for index in range(4):
        rows.append(_row(f"a{index}", "q-train", "train", "positive" if index == 0 else "negative",
                         3 if index == 0 else 0, 2 if index == 0 else 0))
    for index in range(4):
        rows.append(_row(f"b{index}", "q-test", "test", "positive" if index == 0 else "negative",
                         3 if index == 0 else 0, 3 if index == 0 else 0))
    source, queue, report = (tmp_path / name for name in ("source.csv", "queue.csv", "report.json"))
    _write(source, rows)
    summary = preparer(source, queue, report, sample_rate=.5)
    assert summary["automated_disagreements"] == 1
    assert summary["test_agreements_requiring_human_review"] == 4
    assert summary["review_queue_examples"] == 8
    with queue.open(encoding="utf-8", newline="") as stream:
        reviewed = list(csv.DictReader(stream))
    assert all(not r["relevance"] and not r["human_label"] for r in reviewed)


def test_plan_exclut_automatiquement_une_provenance_pdf_invalide(tmp_path):
    rows = [_row("a", "q1", "train", "positive", 3, 3),
            _row("b", "q1", "train", "negative", 0, 0),
            _row("c", "q1", "train", "hard_negative", 0, 0),
            _row("d", "q1", "train", "negative", 0, 0)]
    source, queue, report = (tmp_path / name for name in ("source.csv", "queue.csv", "report.json"))
    integrity = tmp_path / "integrity.json"
    _write(source, rows)
    integrity.write_text('{"integrity_rejected_example_ids":["a"]}', encoding="utf-8")
    summary = preparer(source, queue, report, integrity_report=integrity)
    assert summary["automatic_integrity_rejections_not_sent_to_humans"] == 1
    with queue.open(encoding="utf-8", newline="") as stream:
        reviewed = list(csv.DictReader(stream))
    assert all(row["example_id"] != "a" for row in reviewed)


def test_fusion_auto_verifie_les_accords_seulement_apres_echantillon_humain(tmp_path):
    source, review, output, report = (tmp_path / name for name in ("source.csv", "review.csv", "merged.csv", "summary.json"))
    sample = _row("sample", "q1", "train", "positive", 3, 3)
    sample["review_reason"] = "agreement_sample"
    sample.update({"reviewer_1": "3", "reviewer_2": "", "reviewer_1_id": "r1", "reviewer_2_id": "",
                   "reviewed_at": "2027-01-01", "adjudicator_id": "", "adjudicated_at": "",
                   "human_label": "3", "relevance": "3", "validation_status": "verified_human"})
    automatic = _row("auto", "q2", "train", "positive", 3, 3)
    _write(source, [_row("sample", "q1", "train", "positive", 3, 3), automatic])
    _write(review, [sample])
    summary = fusionner(source, review, output, report)
    merged = list(csv.DictReader(output.open(encoding="utf-8", newline="")))
    assert summary["human_verified"] == 1
    assert summary["auto_verified"] == 1
    assert merged[1]["validation_status"] == "auto_verified"
    assert merged[1]["human_label"] == ""

