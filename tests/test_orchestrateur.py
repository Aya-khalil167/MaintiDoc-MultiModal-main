"""Test de l'orchestrateur avec de faux agents et de faux LLM (aucun appel à Ollama)."""
import asyncio
import base64
import io

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_ollama")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from PIL import Image

from sav.orchestrateur import SYNTH_PROMPT, _EvidenceSynth, _RuleRouter, build_orchestrator, describe_image


class FauxLLM:
    def __init__(self, texte):
        self.texte, self.appels = texte, []

    def invoke(self, messages):
        self.appels.append(messages)
        return AIMessage(content=self.texte)


class FauxAgent:
    def __init__(self, texte, messages=None):
        self.texte, self.recu, self.messages = texte, None, messages

    async def ainvoke(self, entree):
        self.recu = entree["messages"][-1].content
        return {"messages": self.messages or [AIMessage(content=self.texte)]}


class FauxDrafter:
    def __init__(self):
        self.appels = []

    async def __call__(self, equipment_id, description):
        self.appels.append((equipment_id, description))
        return "Brouillon de ticket T-0007 préparé pour SN-1001. Statut : en_attente_validation."


def lancer(question, dep=None, synth="Voici le diagnostic. Votre ticket a été créé avec succès (T-1234)."):
    dep, gar, dr, sy = dep or FauxAgent("Erreur E42."), FauxAgent("Sous garantie."), FauxDrafter(), FauxLLM(synth)
    graphe = build_orchestrator(FauxLLM('{"depanneur": true, "garantie": false}'), sy, dep, gar, drafter=dr)
    res = asyncio.run(graphe.ainvoke({"question": question, "image_path": None}))
    return res, dep, dr, sy


def test_numero_de_serie_rappele_au_depanneur():
    _, dep, _, _ = lancer("Mon distributeur SN-1001 affiche l'erreur E42, crée-moi un ticket")
    assert "SN-1001" in dep.recu and "Ne le redemande pas" in dep.recu


def test_pas_de_rappel_sans_numero_de_serie():
    _, dep, _, _ = lancer("Mon distributeur affiche l'erreur E42")
    assert "Ne le redemande pas" not in dep.recu


def test_prompt_de_synthese_interdit_les_inventions():
    assert "ne le redemande jamais" in SYNTH_PROMPT
    assert "JAMAIS de ticket" in SYNTH_PROMPT


def test_demande_de_ticket_route_vers_depanneur_et_garantie():
    res, _, _, _ = lancer("SN-1001 erreur E42, crée-moi un ticket")
    assert res["need_depanneur"] and res["need_garantie"]


def test_brouillon_prepare_par_le_code_et_ajoute_a_la_reponse():
    res, dep, dr, sy = lancer("Mon distributeur SN-1001 affiche l'erreur E42, crée-moi un ticket")
    assert dr.appels and dr.appels[0][0] == "SN-1001"
    assert "ne prépare aucun ticket" in dep.recu
    assert res["final"].endswith("Brouillon de ticket T-0007 préparé pour SN-1001. Statut : en_attente_validation.")
    entree_synthese = sy.appels[0][-1].content
    assert "T-0007" not in entree_synthese            # le LLM de synthèse ne reçoit aucune info de ticket


def test_pas_de_brouillon_sans_demande_de_ticket():
    res, _, dr, _ = lancer("Mon distributeur SN-1001 affiche l'erreur E42")
    assert dr.appels == [] and "🎫" not in res["final"]


def test_pas_de_brouillon_sans_numero_de_serie():
    _, _, dr, _ = lancer("Crée-moi un ticket, mon distributeur est en panne")
    assert dr.appels == []


def test_reponse_vide_de_l_agent_replie_sur_les_outils():
    msgs = [AIMessage(content=""), ToolMessage(content="Historique : E42 capteur remplacé", tool_call_id="1")]
    res, _, _, _ = lancer("SN-1001 erreur E42", dep=FauxAgent("", messages=msgs))
    assert "capteur remplacé" in res["rep_depanneur"]


def test_routage_description_photo_seule_sans_recherche_rag():
    route = _RuleRouter().invoke([HumanMessage(content="Décris les informations visibles")])
    assert '"depanneur": false' in route.content


def test_synthese_conserve_description_photo():
    answer = _EvidenceSynth().compose({"image_desc": "Une plaque moteur est visible."})
    assert answer == "Description de l'image : Une plaque moteur est visible."


def test_description_photo_redimensionnee_et_sortie_limitee(tmp_path, monkeypatch):
    path = tmp_path / "photo.png"
    Image.new("RGB", (2400, 1600), "white").save(path)
    received = {}

    def fake_chat(**kwargs):
        received.update(kwargs)
        raw = base64.b64decode(kwargs["messages"][0]["images"][0])
        with Image.open(io.BytesIO(raw)) as image:
            assert max(image.size) <= 1024
        return {"message": {"content": "Une plaque est visible."}}

    monkeypatch.setattr("ollama.chat", fake_chat)
    assert describe_image(str(path)) == "Une plaque est visible."
    assert received["options"] == {"num_ctx": 2048, "num_predict": 96, "temperature": 0}
    prompt = received["messages"][0]["content"]
    assert "3 puces courtes maximum" in prompt
    assert "chaque caractère est lisible" in prompt


def test_demande_description_photo_ne_lance_pas_rag():
    description = "Une pompe bleue est visible, sans code d'erreur."
    dep = FauxAgent("ce texte ne doit pas être appelé")
    graph = build_orchestrator(
        _RuleRouter(), _EvidenceSynth(), dep, FauxAgent("garantie"),
        describe=lambda _: description,
    )
    result = asyncio.run(graph.ainvoke({"question": "Décris les informations visibles", "image_path": "photo"}))
    assert dep.recu is None
    assert result["final"] == "Description de l'image : " + description
