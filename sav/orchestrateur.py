"""Étape 8 – Agent orchestrateur (LangGraph) : question + photo -> agents spécialisés -> réponse finale."""
import asyncio
import base64
import json
import re
import sys
from typing import Optional, TypedDict

import ollama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from sav import config as C
from sav.agent_depanneur import create_depanneur, load_mcp_tools
from sav.agent_garantie import create_garantie

SN_RE = re.compile(r"SN-\d+", re.I)
TICKET_RE = re.compile(r"\bticket", re.I)

ROUTER_PROMPT = (
    "Tu es l'orchestrateur d'un service après-vente. Analyse la demande du client "
    "(et la description de l'image si elle existe) et réponds UNIQUEMENT en JSON : "
    '{"depanneur": true/false, "garantie": true/false}\n'
    "- depanneur = true si la demande contient un problème ou une question technique "
    "(panne, erreur, fonctionnement, réparation, explication), l'historique des interventions "
    "ou un ticket de maintenance.\n"
    "- garantie = true si le client parle de garantie, de couverture, de réparation gratuite "
    "ou donne un numéro de série."
)

SYNTH_PROMPT = (
    "Tu es l'agent orchestrateur d'un SAV. Rédige la réponse finale au client à partir "
    "des résultats des agents ci-dessous. Garde les faits, les chiffres, les sources "
    "[fichier p.N] et les chemins d'images tels quels ; n'invente rien. "
    "Ne parle JAMAIS de ticket, de brouillon ni d'identifiant de ticket : cette information fiable est "
    "ajoutée automatiquement après ta réponse. "
    "Pour la garantie, recopie EXACTEMENT le statut donné par l'agent garantie ; "
    "s'il n'y en a pas, ne dis rien sur la garantie. "
    "Ne contredis jamais un résultat et n'ajoute aucune promesse ni information absente des résultats "
    "(par exemple l'envoi d'un technicien). "
    "Si le numéro de série figure dans la demande du client, ne le redemande jamais. "
    "Ne donne aucune explication technique ni procédure qui ne figure pas dans les résultats. "
    "Réponds dans la langue du client, de façon structurée et concise."
)

class SAVState(TypedDict, total=False):
    question: str
    image_path: Optional[str]
    image_desc: str
    need_depanneur: bool
    need_garantie: bool
    rep_depanneur: str
    rep_garantie: str
    rep_ticket: str
    final: str


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return content or ""


def _reponse(messages) -> str:
    """Dernière réponse textuelle de l'agent ; à défaut (réponse vide), le contenu des outils appelés."""
    for m in reversed(messages):
        if getattr(m, "type", "") == "ai" and _text(m.content).strip():
            return _text(m.content)
    outils = [_text(m.content) for m in messages if getattr(m, "type", "") == "tool"]
    return "\n".join(o for o in outils if o.strip())


def describe_image(path: str) -> str:
    """Décrit la photo / le screenshot avec le modèle de vision (Ollama)."""
    import io
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85, optimize=True)
    b64 = base64.b64encode(buffer.getvalue()).decode()
    r = ollama.chat(
        model=C.VLM_MODEL,
        messages=[{
            "role": "user",
            "content": ("Décris cette image d'un appareil ou d'un écran en 3 puces courtes maximum : "
                        "type d'équipement et composants clairement visibles, message d'erreur exact, "
                        "et voyants. Ne répète aucun objet ou attribut et n'infère pas de composant caché. "
                        "Pour un numéro de série, recopie la valeur exacte seulement si chaque caractère "
                        "est lisible; sinon écris 'numéro non lisible' et ne prétends pas qu'il est lisible. "
                        "Réponds en français, factuellement et sans introduction."),
            "images": [b64],
        }],
        options={"num_ctx": 2048, "num_predict": 96, "temperature": 0},
    )
    return r["message"]["content"].strip()


def build_orchestrator(router_llm, synth_llm, depanneur, garantie, describe=describe_image, drafter=None):
    """drafter(equipment_id, description) -> texte : prépare le brouillon de ticket (outil MCP prepare_ticket_draft)."""
    def full_request(s):
        txt = s["question"]
        if s.get("image_desc"):
            txt += f"\n\n[Description de l'image jointe : {s['image_desc']}]"
        return txt

    def node_image(s: SAVState):
        if s.get("image_path"):
            return {"image_desc": describe(s["image_path"])}
        return {"image_desc": ""}

    def node_route(s: SAVState):
        req = s["question"]
        try:
            out = router_llm.invoke([SystemMessage(content=ROUTER_PROMPT), HumanMessage(content=req)])
            d = json.loads(_text(out.content))
        except Exception:
            d = {}
        garantie_needed = bool(d.get("garantie")) or bool(SN_RE.search(req)) or "garantie" in req.lower()
        depanneur_needed = bool(d.get("depanneur")) or any(
            m in req.lower() for m in ("ticket", "historique", "intervention"))
        if not depanneur_needed and not garantie_needed and not s.get("image_desc"):
            depanneur_needed = True  # par défaut : question technique
        return {"need_depanneur": depanneur_needed, "need_garantie": garantie_needed}

    def after_route(s: SAVState):
        return "depanneur" if s["need_depanneur"] else ("garantie" if s["need_garantie"] else "synthese")

    async def node_depanneur(s: SAVState):
        req = full_request(s)
        m = SN_RE.search(req)
        veut_ticket = bool(m and drafter and TICKET_RE.search(s["question"]))
        if m:  # le petit modèle oublie parfois le numéro de série : on le lui rappelle explicitement
            req += f"\n\n[Numéro de série fourni par le client : {m.group(0).upper()}. Ne le redemande pas.]"
        if veut_ticket:
            req += "\n[Le brouillon de ticket est préparé par l'orchestrateur : ne prépare aucun ticket et n'en parle pas.]"
        r = await depanneur.ainvoke({"messages": [HumanMessage(content=req)]})
        sortie = {"rep_depanneur": _reponse(r["messages"])}
        if veut_ticket:  # déterministe : le code (pas le LLM) prépare le brouillon, via l'outil MCP
            sortie["rep_ticket"] = await drafter(m.group(0).upper(), full_request(s))
        return sortie

    def after_depanneur(s: SAVState):
        return "garantie" if s["need_garantie"] else "synthese"

    async def node_garantie(s: SAVState):
        m = SN_RE.search(full_request(s))
        # requête ciblée : seulement la vérification de garantie (évite de mélanger avec la question technique)
        req = (f"Vérifie la garantie du produit {m.group(0).upper()}." if m
               else "Le client demande une vérification de garantie mais n'a pas fourni de numéro de série.")
        r = await garantie.ainvoke({"messages": [HumanMessage(content=req)]})
        return {"rep_garantie": _text(r["messages"][-1].content)}

    def node_synthese(s: SAVState):
        compose = getattr(synth_llm, "compose", None)
        if compose:
            final = compose(s)
            if s.get("rep_ticket"):
                final += "\n\n🎫 " + s["rep_ticket"]
            return {"final": final}
        parts = [f"Demande du client : {full_request(s)}"]
        if s.get("rep_depanneur"):
            parts.append(f"Résultat de l'agent dépanneur :\n{s['rep_depanneur']}")
        if s.get("rep_garantie"):
            parts.append(f"Résultat de l'agent garantie :\n{s['rep_garantie']}")
        out = synth_llm.invoke([SystemMessage(content=SYNTH_PROMPT), HumanMessage(content="\n\n".join(parts))])
        final = _text(out.content)
        if s.get("rep_ticket"):  # fait vérifié, écrit par le code : identifiant et statut réels du brouillon
            final += "\n\n🎫 " + s["rep_ticket"]
        return {"final": final}

    g = StateGraph(SAVState)
    g.add_node("image", node_image)
    g.add_node("route", node_route)
    g.add_node("depanneur", node_depanneur)
    g.add_node("garantie", node_garantie)
    g.add_node("synthese", node_synthese)
    g.add_edge(START, "image")
    g.add_edge("image", "route")
    g.add_conditional_edges("route", after_route, ["depanneur", "garantie", "synthese"])
    g.add_conditional_edges("depanneur", after_depanneur, ["garantie", "synthese"])
    g.add_edge("garantie", "synthese")
    g.add_edge("synthese", END)
    return g.compile()


class _McpDepanneur:
    """Appelle explicitement l'outil MCP adapté; le petit modèle n'a pas besoin du tool calling."""

    def __init__(self, tools):
        self.tools = {tool.name: tool for tool in tools}

    async def ainvoke(self, state):
        question = next((m.content for m in reversed(state["messages"])
                         if getattr(m, "type", "") == "human"), "")
        serial = SN_RE.search(question)
        lower = question.casefold()
        calls = []
        if serial and any(word in lower for word in ("historique", "intervention", "réparé", "remplacé")):
            calls.append(("get_equipment_history", {"equipment_id": serial.group(0).upper()}))
        if serial and TICKET_RE.search(question):
            calls.append(("get_open_tickets", {"equipment_id": serial.group(0).upper()}))
        if not calls or any(code in lower for code in ("erreur", "code", "panne", "surchauffe")):
            calls.append(("rag_multimodal", {"question": question}))
        results = []
        for name, arguments in calls:
            result = await self.tools[name].ainvoke(arguments)
            text = _text(result)
            if name == "rag_multimodal":
                blocks = [block.strip() for block in text.split("\n\n---\n\n") if block.strip()]
                text = "\n\n---\n\n".join(
                    block if len(block) <= 700 else block[:700].rstrip() + "… [extrait raccourci]"
                    for block in blocks[:2]
                )
            results.append(text)
        return {"messages": [AIMessage(content="\n\n".join(x for x in results if x))]}


class _DirectWarranty:
    """Vérifie localement la garantie sans demander un appel d'outil au modèle."""

    async def ainvoke(self, state):
        from sav.garantie import verifier_garantie_produit
        question = next((m.content for m in reversed(state["messages"])
                         if getattr(m, "type", "") == "human"), "")
        serial = SN_RE.search(question)
        result = (verifier_garantie_produit.invoke({"numero_serie": serial.group(0).upper()})
                  if serial else "Aucun numéro de série fourni; statut de garantie inconnu.")
        return {"messages": [AIMessage(content=str(result))]}


class _RuleRouter:
    """Routage léger et prédictible pour éviter une génération lente avant chaque outil."""

    def invoke(self, messages):
        question = _text(messages[-1].content).casefold()
        warranty = bool(SN_RE.search(question)) or "garantie" in question
        technical_terms = ("moteur", "pompe", "panne", "erreur", "code", "surchauffe",
                           "historique", "intervention", "ticket", "fonctionne", "réparer",
                           "vérification", "diagnostic", "motor", "pump", "fault", "error",
                           "overheat", "maintenance", "check", "how", "why")
        depanneur = any(word in question for word in technical_terms)
        return AIMessage(content=json.dumps({"depanneur": depanneur, "garantie": warranty}))


class _EvidenceSynth:
    """Garde les passages sourcés tels quels; aucune procédure n'est ajoutée au contexte."""

    def compose(self, state):
        sections = []
        if state.get("image_desc"):
            sections.append("Description de l'image : " + state["image_desc"][:1200])
        if state.get("rep_depanneur"):
            sections.append(state["rep_depanneur"])
        if state.get("rep_garantie"):
            sections.append(state["rep_garantie"])
        return "\n\n".join(sections) or "Aucun résultat vérifié pour cette demande."


async def create_orchestrator():
    tools = await load_mcp_tools()
    depanneur = _McpDepanneur(tools)
    garantie = _DirectWarranty()
    router = _RuleRouter()
    synth = _EvidenceSynth()
    outil = next(t for t in tools if t.name == "prepare_ticket_draft")

    async def drafter(equipment_id, description):
        return _text(await outil.ainvoke({"equipment_id": equipment_id, "description": description}))

    return build_orchestrator(router, synth, depanneur, garantie, drafter=drafter)


async def ask(question: str, image_path: Optional[str] = None) -> SAVState:
    graph = await create_orchestrator()
    return await graph.ainvoke({"question": question, "image_path": image_path})


if __name__ == "__main__":
    args = sys.argv[1:]
    img = None
    if "--image" in args:
        i = args.index("--image")
        img = args[i + 1]
        args = args[:i] + args[i + 2:]
    q = " ".join(args) or "Mon distributeur SN-1001 affiche une erreur, est-il sous garantie ?"
    res = asyncio.run(ask(q, img))
    if res.get("image_desc"):
        print("\n[Description de l'image]\n" + res["image_desc"])
    print(f"\n[Routage] dépanneur={res['need_depanneur']} | garantie={res['need_garantie']}")
    print("\nRéponse finale :\n" + res["final"])
