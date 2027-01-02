import csv

import pytest

from finetune.entrainer_crossencoder import charger_exemples


def test_fine_tuning_refuse_les_labels_automatiques(tmp_path):
    dataset = tmp_path / "candidats.csv"
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["query_id", "question", "passage_id", "passage",
            "split", "validation_status", "human_label", "relevance"])
        writer.writeheader()
        writer.writerow({"query_id": "q1", "question": "Question?", "passage_id": "p1",
                         "passage": "Passage", "split": "train", "validation_status": "pending_human",
                         "human_label": "", "relevance": ""})
    with pytest.raises(ValueError, match="Fine-tuning bloqué"):
        charger_exemples(dataset)
