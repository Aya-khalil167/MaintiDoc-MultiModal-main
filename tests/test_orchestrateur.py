"""Test de l'orchestrateur avec de faux agents et de faux LLM (aucun appel à Ollama)."""
import asyncio

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_ollama")

from langchain_core.messages import AIMessage

from sav.orchestrateur import SYNTH_PROMPT, build_orchestrator


class FauxLLM:
    def __init__(self, texte):
        self.texte, self.appels = texte, []

    def invoke(self, messages):
        self.appels.append(messages)
        return AIMessage(content=self.texte)


class FauxAgent:
    def __init__(self, texte):
        self.texte, self.recu = texte, None

    async def ainvoke(self, entree):
        self.recu = entree["messages"][-1].content
        return {"messages": [AIMessage(content=self.texte)]}


def lancer(question):
    dep, gar = FauxAgent("Brouillon T-0001 préparé."), FauxAgent("Sous garantie.")
    graphe = build_orchestrator(FauxLLM('{"depanneur": true, "garantie": false}'), FauxLLM("ok"), dep, gar)
    res = asyncio.run(graphe.ainvoke({"question": question, "image_path": None}))
    return res, dep, gar


def test_numero_de_serie_rappele_au_depanneur():
    _, dep, _ = lancer("Mon distributeur SN-1001 affiche l'erreur E42, crée-moi un ticket")
    assert "SN-1001" in dep.recu and "Ne le redemande pas" in dep.recu


def test_pas_de_rappel_sans_numero_de_serie():
    _, dep, _ = lancer("Mon distributeur affiche l'erreur E42")
    assert "Ne le redemande pas" not in dep.recu


def test_prompt_de_synthese_interdit_les_inventions():
    assert "ne le redemande jamais" in SYNTH_PROMPT
    assert "T-xxxx" in SYNTH_PROMPT


def test_demande_de_ticket_route_vers_depanneur_et_garantie():
    res, _, _ = lancer("SN-1001 erreur E42, crée-moi un ticket")
    assert res["need_depanneur"] and res["need_garantie"]
