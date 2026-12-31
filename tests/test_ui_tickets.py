"""Test du panneau Streamlit des tickets (streamlit.testing.v1.AppTest) : approbation, droits, refus, annulation."""
import json

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from sav import maintenance as M
from sav import securite as S

SCRIPT = "from sav.ui_tickets import panneau_tickets\npanneau_tickets()\n"
DESC = "Erreur E42 sur le distributeur, il ne sert plus de boissons."


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    users = tmp_path / "utilisateurs.json"
    users.write_text(json.dumps({"aya": "technicien", "stagiaire": "lecteur"}))
    monkeypatch.setattr(S, "UTILISATEURS", users)
    monkeypatch.setattr(S, "SECRET_FILE", tmp_path / ".secret")
    monkeypatch.setattr(M, "TICKETS", tmp_path / "tickets.json")
    monkeypatch.delenv("SAV_SECRET", raising=False)
    M.preparer_ticket("SN-1001", DESC, classer=lambda d: {"categorie": "bug", "priorite": "haute",
                                                         "bloquant": True, "valide": True})


def lancer():
    at = AppTest.from_string(SCRIPT)
    at.run()
    assert not at.exception
    return at


def bouton(at, prefixe):
    return next(b for b in at.sidebar.button if b.key.startswith(prefixe))


def test_technicien_approuve():
    at = lancer()
    bouton(at, "ok_").click().run()
    assert not at.exception
    assert [t["statut"] for t in M.lister_tickets()] == [M.OUVERT]
    assert M.lister_tickets()[0]["approuve_par"] == "aya"


def test_lecteur_boutons_desactives():
    at = lancer()
    at.sidebar.selectbox(key="utilisateur").select("stagiaire").run()
    assert all(b.disabled for b in at.sidebar.button)
    assert M.get_open_tickets("SN-1001") == []


def test_refuser_et_annuler():
    at = lancer()
    bouton(at, "no_").click().run()
    assert M.lister_tickets()[0]["statut"] == M.REFUSE
    M.preparer_ticket("SN-1001", DESC, classer=lambda d: {"categorie": "bug", "priorite": "haute",
                                                         "bloquant": True, "valide": True})
    at = lancer()
    bouton(at, "an_").click().run()
    assert M.lister_tickets()[-1]["statut"] == M.ANNULE


def test_correction_humaine_tracee():
    at = lancer()
    at.sidebar.selectbox(key="pri_T-0001").select("basse")
    bouton(at, "ok_").click().run()
    t = M.lister_tickets()[0]
    assert t["priorite"] == "basse" and t["corrections_humaines"]["priorite"]["avant"] == "haute"
