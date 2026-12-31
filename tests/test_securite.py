"""Tests de sécurité : jetons d'approbation signés et rôles (lancer depuis la racine : python -m pytest)."""
import json

import pytest

from sav import securite as S


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    users = tmp_path / "utilisateurs.json"
    users.write_text(json.dumps({"aya": "technicien", "stagiaire": "lecteur"}))
    monkeypatch.setattr(S, "UTILISATEURS", users)
    monkeypatch.setattr(S, "SECRET_FILE", tmp_path / ".secret")
    monkeypatch.delenv("SAV_SECRET", raising=False)


ARGS = ("SN-1001", "Panne du distributeur", "Le distributeur ne démarre plus.")


def test_jeton_valide():
    jeton = S.creer_jeton("T-0001", *ARGS, "aya")
    assert S.verifier_jeton(jeton, *ARGS)["u"] == "aya"


def test_lecteur_ne_peut_pas_approuver():
    with pytest.raises(S.AccesRefuse):
        S.creer_jeton("T-0001", *ARGS, "stagiaire")


def test_utilisateur_inconnu_refuse():
    with pytest.raises(S.AccesRefuse):
        S.creer_jeton("T-0001", *ARGS, "inconnu")


def test_jeton_absent_ou_mal_forme():
    for mauvais in ("", "abc", None):
        with pytest.raises(S.JetonInvalide):
            S.verifier_jeton(mauvais, *ARGS)


def test_jeton_falsifie():
    corps, sig = S.creer_jeton("T-0001", *ARGS, "aya").rsplit(".", 1)
    with pytest.raises(S.JetonInvalide):
        S.verifier_jeton(f"{corps}.{'0' * len(sig)}", *ARGS)


def test_contenu_modifie_apres_approbation():
    jeton = S.creer_jeton("T-0001", *ARGS, "aya")
    with pytest.raises(S.JetonInvalide):
        S.verifier_jeton(jeton, "SN-1001", "Panne du distributeur", "Description différente")


def test_jeton_expire():
    jeton = S.creer_jeton("T-0001", *ARGS, "aya", maintenant=1_000)
    with pytest.raises(S.JetonInvalide):
        S.verifier_jeton(jeton, *ARGS, maintenant=1_000 + S.DUREE_JETON + 1)


def test_empreinte_insensible_aux_espaces_et_a_la_casse_du_sn():
    assert S.empreinte_contenu("sn-1001", " Panne ", "a  b") == S.empreinte_contenu("SN-1001", "Panne", "a b")


def test_jeton_invalide_si_le_secret_change(monkeypatch):
    monkeypatch.setenv("SAV_SECRET", "secret-A")
    jeton = S.creer_jeton("T-0001", *ARGS, "aya")
    monkeypatch.setenv("SAV_SECRET", "secret-B")
    with pytest.raises(S.JetonInvalide):
        S.verifier_jeton(jeton, *ARGS)


def test_session_valide_expiree_et_confusion_de_jetons():
    session = S.creer_session("aya", maintenant=1_000)
    assert S.verifier_session(session, maintenant=1_001) == "aya"
    with pytest.raises(S.JetonInvalide):
        S.verifier_session(session, maintenant=1_000 + S.DUREE_SESSION + 1)
    approbation = S.creer_jeton("T-0001", *ARGS, "aya")
    with pytest.raises(S.JetonInvalide):
        S.verifier_session(approbation)           # un jeton d'approbation n'ouvre pas de session
    with pytest.raises(S.JetonInvalide):
        S.verifier_jeton(session, *ARGS)          # une session ne vaut pas approbation


def test_session_falsifiee_ou_compte_inconnu():
    corps, sig = S.creer_session("aya").rsplit(".", 1)
    with pytest.raises(S.JetonInvalide):
        S.verifier_session(f"{corps}.{'0' * len(sig)}")
    with pytest.raises(S.AccesRefuse):
        S.creer_session("inconnu")
