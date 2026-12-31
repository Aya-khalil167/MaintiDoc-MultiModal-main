"""Tests du workflow de tickets : brouillon -> approbation humaine -> création (python -m pytest)."""
import json

import pytest

from sav import maintenance as M
from sav import securite as S


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    users = tmp_path / "utilisateurs.json"
    users.write_text(json.dumps({"aya": "technicien", "stagiaire": "lecteur"}))
    monkeypatch.setattr(S, "UTILISATEURS", users)
    monkeypatch.setattr(S, "SECRET_FILE", tmp_path / ".secret")
    monkeypatch.setattr(M, "TICKETS", tmp_path / "tickets.json")
    monkeypatch.delenv("SAV_SECRET", raising=False)


def faux_classeur(_):
    return {"categorie": "bug", "priorite": "haute", "bloquant": True, "valide": True}


DESC = "Erreur E42 sur le distributeur, il ne sert plus de boissons."


def brouillon(desc=DESC, sn="SN-1001"):
    return M.preparer_ticket(sn, desc, classer=faux_classeur)


def test_brouillon_ne_cree_pas_de_ticket():
    t = brouillon()
    assert t["statut"] == M.EN_ATTENTE
    assert M.get_open_tickets("SN-1001") == []


def test_numero_serie_inconnu():
    assert "erreur" in brouillon(sn="SN-9999")


def test_brouillon_idempotent():
    a, b = brouillon(), brouillon()
    assert b["id"] == a["id"] and b["doublon"]
    assert len(M.lister_tickets()) == 1


def test_parcours_complet():
    t = brouillon()
    jeton = M.approuver_brouillon(t["id"], "aya", {"priorite": "moyenne"})
    ouvert = M.create_ticket(t["equipment_id"], t["title"], t["description"], jeton)
    assert ouvert["statut"] == M.OUVERT and ouvert["approuve_par"] == "aya"
    assert ouvert["priorite"] == "moyenne" and ouvert["corrections_humaines"]["priorite"]["avant"] == "haute"
    assert [x["id"] for x in M.get_open_tickets("sn-1001")] == [t["id"]]


def test_create_sans_jeton_refuse():
    t = brouillon()
    for mauvais in ("", None, "n.importe.quoi"):
        with pytest.raises(S.JetonInvalide):
            M.create_ticket(t["equipment_id"], t["title"], t["description"], mauvais)
    assert M.get_open_tickets("SN-1001") == []


def test_contenu_modifie_apres_approbation():
    t = brouillon()
    jeton = M.approuver_brouillon(t["id"], "aya")
    with pytest.raises(S.JetonInvalide):
        M.create_ticket(t["equipment_id"], t["title"], "Description modifiée par l'agent", jeton)


def test_lecteur_ne_peut_pas_approuver_ni_annuler():
    t = brouillon()
    with pytest.raises(S.AccesRefuse):
        M.approuver_brouillon(t["id"], "stagiaire")
    with pytest.raises(S.AccesRefuse):
        M.annuler_brouillon(t["id"], "stagiaire")


def test_rejeu_du_jeton_sans_doublon():
    t = brouillon()
    jeton = M.approuver_brouillon(t["id"], "aya")
    a = M.create_ticket(t["equipment_id"], t["title"], t["description"], jeton)
    b = M.create_ticket(t["equipment_id"], t["title"], t["description"], jeton)
    assert a["id"] == b["id"] and b["doublon"]
    assert len(M.get_open_tickets("SN-1001")) == 1


def test_nouveau_brouillon_apres_ouverture_renvoie_le_ticket_existant():
    t = brouillon()
    M.create_ticket(t["equipment_id"], t["title"], t["description"], M.approuver_brouillon(t["id"], "aya"))
    assert brouillon()["id"] == t["id"] and len(M.lister_tickets()) == 1


def test_annulation_puis_creation_impossible():
    t = brouillon()
    jeton = M.approuver_brouillon(t["id"], "aya")
    assert M.annuler_brouillon(t["id"], "aya")["statut"] == M.ANNULE
    with pytest.raises(S.JetonInvalide):
        M.create_ticket(t["equipment_id"], t["title"], t["description"], jeton)
    assert M.get_open_tickets("SN-1001") == []


def test_refus_puis_nouveau_brouillon_possible():
    t = brouillon()
    assert M.refuser_brouillon(t["id"], "aya")["statut"] == M.REFUSE
    assert brouillon()["id"] != t["id"]


def test_double_decision_renvoie_none():
    t = brouillon()
    M.refuser_brouillon(t["id"], "aya")
    assert M.approuver_brouillon(t["id"], "aya") is None
    assert M.annuler_brouillon(t["id"], "aya") is None


def test_ancien_ticket_normalise(tmp_path):
    (tmp_path / "tickets.json").write_text(json.dumps([{
        "id": "T-0001", "numero_serie": "SN-1001", "description": "Vieux ticket", "categorie": "bug",
        "priorite": "haute", "bloquant": True, "statut": "valide", "decide_le": None}]))
    t = M.lister_tickets()[0]
    assert t["equipment_id"] == "SN-1001" and t["statut"] == M.OUVERT
    assert M.get_open_tickets("SN-1001")


def test_historique():
    assert M.get_equipment_history("sn-1001")[0]["date"] >= M.get_equipment_history("SN-1001")[-1]["date"]


def test_approuver_et_creer():
    t = brouillon()
    ouvert = M.approuver_et_creer(t["id"], "aya")
    assert ouvert["statut"] == M.OUVERT
    assert M.approuver_et_creer(t["id"], "aya") is None          # déjà traité
    with pytest.raises(S.AccesRefuse):
        M.approuver_et_creer(brouillon("Autre panne : fuite d'eau")["id"], "stagiaire")


def test_texte_ticket_deja_ouvert():
    t = brouillon()
    M.approuver_et_creer(t["id"], "aya")
    texte = M.ticket_texte(brouillon())
    assert "déjà OUVERT" in texte and "approbation humaine" not in texte
    assert "en_attente_validation" in M.ticket_texte(brouillon("Autre panne : fuite d'eau"))
