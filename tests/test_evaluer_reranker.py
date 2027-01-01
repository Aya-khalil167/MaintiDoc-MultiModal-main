import csv

import pytest

from finetune.evaluer_reranker import lire_jugements, ndcg_at_k, reciprocal_rank


def test_metriques_parfaites():
    assert ndcg_at_k([3, 2, 0]) == 1.0
    assert reciprocal_rank([0, 2, 3]) == 0.5


def test_lit_les_jugements_du_split_demande(tmp_path):
    chemin = tmp_path / "jugements.csv"
    colonnes = ["query_id", "question", "passage_id", "passage", "document", "page", "relevance", "split"]
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=colonnes)
        writer.writeheader()
        writer.writerow(dict(query_id="q1", question="pompe", passage_id="p1", passage="texte",
                             document="manuel.pdf", page=2, relevance=3, split="test"))
        writer.writerow(dict(query_id="q2", question="moteur", passage_id="p2", passage="texte",
                             document="manuel.pdf", page=3, relevance=1, split="train"))
    groupes = lire_jugements(chemin, "test")
    assert list(groupes) == ["q1"]
    assert groupes["q1"][0]["page"] == 2


def test_refuse_page_invalide(tmp_path):
    chemin = tmp_path / "jugements.csv"
    chemin.write_text(
        "query_id,question,passage_id,passage,document,page,relevance,split\n"
        "q1,pompe,p1,texte,manuel.pdf,0,3,test\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="page"):
        lire_jugements(chemin, "test")
