import csv

import pytest

from finetune.evaluer_reranker import lire_jugements, ndcg_at_k, reciprocal_rank


def test_metriques_parfaites():
    assert ndcg_at_k([3, 2, 0]) == 1.0
    assert reciprocal_rank([0, 2, 3]) == 0.5


def test_lit_les_jugements_du_split_demande(tmp_path):
    chemin = tmp_path / "jugements.csv"
    colonnes = ["query_id", "question", "passage_id", "passage", "document", "page", "relevance", "split",
                "human_label", "validation_status", "reviewer_1", "reviewer_2", "reviewer_1_id", "reviewer_2_id"]
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.DictWriter(fichier, fieldnames=colonnes)
        writer.writeheader()
        writer.writerow(dict(query_id="q1", question="pompe", passage_id="p1", passage="texte",
                             document="manuel.pdf", page=2, relevance=3, split="test", human_label=3,
                             validation_status="verified_agreement", reviewer_1=3, reviewer_2=3,
                             reviewer_1_id="r1", reviewer_2_id="r2"))
        for index in range(2, 5):
            writer.writerow(dict(query_id="q1", question="pompe", passage_id=f"p{index}", passage="texte",
                                 document="manuel.pdf", page=index, relevance=0, split="test", human_label=0,
                                 validation_status="verified_agreement", reviewer_1=0, reviewer_2=0,
                                 reviewer_1_id="r1", reviewer_2_id="r2"))
        writer.writerow(dict(query_id="q2", question="moteur", passage_id="p2", passage="texte",
                             document="manuel.pdf", page=3, relevance=1, split="train", human_label=1,
                             validation_status="verified_agreement", reviewer_1=1, reviewer_2=1,
                             reviewer_1_id="r1", reviewer_2_id="r2"))
    groupes = lire_jugements(chemin, "test")
    assert list(groupes) == ["q1"]
    assert groupes["q1"][0]["page"] == 2


def test_refuse_page_invalide(tmp_path):
    chemin = tmp_path / "jugements.csv"
    chemin.write_text(
        "query_id,question,passage_id,passage,document,page,relevance,split,human_label,validation_status,reviewer_1_id,reviewer_2_id\n"
        "q1,pompe,p1,texte,manuel.pdf,0,3,test,3,verified_agreement,r1,r2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="page"):
        lire_jugements(chemin, "test")


def test_refuse_un_label_qui_n_est_pas_valide_par_des_humains(tmp_path):
    chemin = tmp_path / "jugements.csv"
    chemin.write_text(
        "query_id,question,passage_id,passage,document,page,relevance,split,human_label,validation_status,reviewer_1_id,reviewer_2_id\n"
        "q1,pompe,p1,texte,manuel.pdf,2,3,test,3,pending_human,,\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="jugements humains validés"):
        lire_jugements(chemin, "test")
