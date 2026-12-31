"""Tests du serveur MCP (outils exposés, create_ticket protégé) et de la liste blanche de l'agent."""
import asyncio
import json
import sys
import types

import pytest

pytest.importorskip("mcp.server.fastmcp", reason="mcp<2 requis (pip install -r requirements-sav.txt)")

from sav import maintenance as M
from sav import securite as S
from sav.politique_outils import OUTILS_AGENT, filtrer_outils

DESC = "Erreur E42 sur le distributeur, il ne sert plus de boissons."


@pytest.fixture
def srv(tmp_path, monkeypatch):
    users = tmp_path / "utilisateurs.json"
    users.write_text(json.dumps({"aya": "technicien", "stagiaire": "lecteur"}))
    monkeypatch.setattr(S, "UTILISATEURS", users)
    monkeypatch.setattr(S, "SECRET_FILE", tmp_path / ".secret")
    monkeypatch.setattr(M, "TICKETS", tmp_path / "tickets.json")
    monkeypatch.delenv("SAV_SECRET", raising=False)
    faux_rag = types.ModuleType("sav.rag")                # évite chromadb et les modèles d'embeddings
    faux_rag.rag_search = lambda q: f"[faux rag] {q}"
    monkeypatch.setitem(sys.modules, "sav.rag", faux_rag)
    faux_clf = types.ModuleType("sav.ticket_classifier")  # évite torch / le modèle fine-tuné
    faux_clf.classer = lambda d: {"categorie": "bug", "priorite": "haute", "bloquant": True, "valide": True}
    monkeypatch.setitem(sys.modules, "sav.ticket_classifier", faux_clf)
    sys.modules.pop("sav.mcp_server", None)
    import sav.mcp_server as module
    return module


def test_outils_exposes(srv):
    noms = {t.name for t in asyncio.run(srv.mcp.list_tools())}
    assert noms == {"rag_multimodal", "get_equipment_history", "get_open_tickets",
                    "prepare_ticket_draft", "create_ticket"}


def test_liste_blanche_agent_sans_create_ticket(srv):
    tools = asyncio.run(srv.mcp.list_tools())
    gardes = {t.name for t in filtrer_outils(tools)}
    assert "create_ticket" not in gardes
    assert gardes == OUTILS_AGENT


def test_historique_via_mcp(srv):
    assert "SN-1001" in srv.get_equipment_history("SN-1001")


def test_create_ticket_sans_jeton_refuse(srv):
    assert srv.create_ticket("SN-1001", "x", DESC, "").startswith("REFUSÉ")
    assert srv.get_open_tickets("SN-1001").startswith("Aucun ticket ouvert")


def test_parcours_agent_puis_humain(srv):
    msg = srv.prepare_ticket_draft("SN-1001", DESC)               # l'agent prépare
    assert "en_attente_validation" in msg
    assert srv.get_open_tickets("SN-1001").startswith("Aucun ticket ouvert")
    t = M.lister_tickets()[0]
    jeton = M.approuver_brouillon(t["id"], "aya")                 # l'humain approuve (hors agent)
    assert "ouvert" in srv.create_ticket(t["equipment_id"], t["title"], t["description"], jeton)
    assert t["id"] in srv.get_open_tickets("SN-1001")
    assert "aucun doublon" in srv.create_ticket(t["equipment_id"], t["title"], t["description"], jeton)


def test_create_ticket_contenu_modifie_refuse(srv):
    srv.prepare_ticket_draft("SN-1001", DESC)
    t = M.lister_tickets()[0]
    jeton = M.approuver_brouillon(t["id"], "aya")
    assert srv.create_ticket(t["equipment_id"], t["title"], "autre texte", jeton).startswith("REFUSÉ")
    assert M.get_open_tickets("SN-1001") == []
