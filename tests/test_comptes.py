import json

import pytest

from sav import comptes as C
from sav import securite as S


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    users = tmp_path / "utilisateurs.json"
    users.write_text(json.dumps({"aya": "technicien", "stagiaire": "lecteur"}))
    monkeypatch.setattr(S, "UTILISATEURS", users)
    monkeypatch.setattr(C, "COMPTES", tmp_path / "comptes.json")
    monkeypatch.setattr(C, "ITERATIONS", 1_000)     # rapide pour les tests


def test_authentification():
    C.definir_mot_de_passe("aya", "motdepasse-solide")
    assert C.authentifier("aya", "motdepasse-solide")
    assert not C.authentifier("aya", "mauvais-mot-de-passe")
    assert not C.authentifier("inconnu", "motdepasse-solide")
    assert not C.authentifier("stagiaire", "motdepasse-solide")      # pas de mot de passe défini


def test_aucun_mot_de_passe_en_clair():
    C.definir_mot_de_passe("aya", "motdepasse-solide")
    assert "motdepasse-solide" not in C.COMPTES.read_text()


def test_mot_de_passe_trop_court_ou_utilisateur_inconnu():
    with pytest.raises(ValueError):
        C.definir_mot_de_passe("aya", "court")
    with pytest.raises(S.AccesRefuse):
        C.definir_mot_de_passe("inconnu", "motdepasse-solide")


def test_deux_empreintes_differentes_pour_le_meme_mot_de_passe():
    C.definir_mot_de_passe("aya", "motdepasse-solide")
    a = json.loads(C.COMPTES.read_text())["aya"]["hash"]
    C.definir_mot_de_passe("aya", "motdepasse-solide")
    assert a != json.loads(C.COMPTES.read_text())["aya"]["hash"]     # sel aléatoire
