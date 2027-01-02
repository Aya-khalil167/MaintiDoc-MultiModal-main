import csv

import pytest

from finetune.entrainer_crossencoder import charger_exemples


def test_fine_tuning_refuse_les_labels_automatiques(tmp_path):
    dataset = tmp_path / "candidats.csv"
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["query_id", "question", "passage_id", "passage",
            "split", "validation_status", "human_label", "relevance"])
        writer.writeheader()
        for index in range(4):
            writer.writerow({"query_id": "q1", "question": "Question?", "passage_id": f"p{index}",
                             "passage": "Passage", "split": "train", "validation_status": "pending_human",
                             "human_label": "", "relevance": ""})
    with pytest.raises(ValueError, match="trop peu de questions entièrement validées humainement"):
        charger_exemples(dataset)


def test_donnees_auto_verifiees_train_val_et_test_humain_sont_separees(tmp_path):
    dataset = tmp_path / "hybride.csv"
    columns = ["query_id", "question", "passage_id", "passage", "split", "validation_status",
               "human_label", "relevance", "auto_label", "auto_qc_status", "auto_qc_sample_size",
               "auto_qc_stratum_size", "auto_qc_sample_precision", "auto_qc_justification",
               "reviewer_1_id", "reviewer_2_id", "reviewer_1", "reviewer_2"]
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for split, queries in (("train", 80), ("validation", 20), ("test", 20)):
            for query in range(queries):
                for candidate in range(4):
                    row = {"query_id": f"{split}-{query}", "question": "Question?",
                           "passage_id": f"{split}-{query}-{candidate}", "passage": "Passage",
                           "split": split, "auto_label": "3" if candidate == 0 else "0"}
                    if split == "test":
                        row.update(validation_status="verified_human", human_label=row["auto_label"],
                                   relevance=row["auto_label"], reviewer_1_id="personne-1",
                                   reviewer_2_id="", reviewer_1=row["auto_label"], reviewer_2="")
                    else:
                        row.update(validation_status="auto_verified", human_label="", relevance=row["auto_label"],
                                   auto_qc_status="sampled_stratum_precision_passed", auto_qc_sample_size="30",
                                   auto_qc_stratum_size="50", auto_qc_justification="revue de l'échantillon",
                                   auto_qc_sample_precision="0.9")
                    writer.writerow(row)
    train, validation, _ = charger_exemples(dataset)
    assert len(train) == 80 * 4
    assert len(validation) == 20 * 4
    assert all(row["split"] != "test" for row in train + validation)
