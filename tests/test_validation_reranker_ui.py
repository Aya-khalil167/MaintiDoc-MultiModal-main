import csv
import io
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


PAGE = Path(__file__).resolve().parents[1] / "pages" / "2_Validation_reranker.py"


def _csv_row(first="", second="", first_id="", second_id=""):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["query_id", "question", "passage_id", "passage",
        "document", "page", "split", "reviewer_1", "reviewer_2", "reviewer_1_id", "reviewer_2_id"])
    writer.writeheader()
    writer.writerow({"query_id": "q1", "question": "Question test?", "passage_id": "p1",
        "passage": "Passage sourcé de test", "document": "manuel.pdf", "page": "1", "split": "test",
        "reviewer_1": first, "reviewer_2": second, "reviewer_1_id": first_id, "reviewer_2_id": second_id})
    return output.getvalue().encode()


def _open(content, reviewer, mode="Arbitrer un désaccord humain"):
    app = AppTest.from_file(str(PAGE))
    app.run()
    app.file_uploader[0].upload("candidats.csv", content, "text/csv").run()
    app.text_input(key="reviewer_id").set_value(reviewer)
    app.radio[0].set_value(mode).run()
    return app


def test_arbitrage_par_une_troisieme_personne():
    app = _open(_csv_row("1", "3", "reviewer-a", "reviewer-b"), "reviewer-c")
    app.radio[1].set_value("Pertinent").run()
    app.button[0].click().run()
    row = app.session_state["review_rows"][0]
    assert row["human_label"] == "2"
    assert row["validation_status"] == "adjudicated"
    assert row["adjudicator_id"] == "reviewer-c"
    assert not app.exception


def test_un_des_validateurs_ne_peut_pas_arbitrer_son_desaccord():
    app = _open(_csv_row("1", "3", "reviewer-a", "reviewer-b"), "reviewer-a")
    app.radio[1].set_value("Pertinent").run()
    app.button[0].click().run()
    assert any("distinct" in error.value.lower() for error in app.error)


def test_un_seul_jugement_humain_valide_un_cas_cible():
    app = _open(_csv_row(), "reviewer-a", mode="Valider un cas prioritaire")
    app.radio[1].set_value("Pertinent").run()
    app.button[0].click().run()
    row = app.session_state["review_rows"][0]
    assert row["validation_status"] == "verified_human"
    assert row["human_label"] == "2"
    assert row["reviewer_1_id"] == "reviewer-a"
    assert not app.exception
